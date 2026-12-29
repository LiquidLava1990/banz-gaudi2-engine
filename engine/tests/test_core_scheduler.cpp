// Core scheduler tests: rules, a property test over every chat count on all six card layouts (chats come, leave and
// are cut off), the bucket fallback, the off switch and the model name guard. --print adds the padded share table.
#include "banz/core/scheduler.hpp"
#include "banz/core/sched_trace.hpp"
#include "banz/core/sched_wait.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef BANZ_SCHED_SOURCE_DIR
#define BANZ_SCHED_SOURCE_DIR "."
#endif

namespace {

using namespace banz::core::sched;

int g_fail = 0;
int g_pass = 0;
bool g_print = false;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::printf("FAIL %s\n", what.c_str());
}

// The full speed chat count the spec gives each layout (owner ruling GW_OWNER_ALL_CHAT_COUNTS; TP2 as proposed).
struct LayoutCase {
    const char* name;
    uint32_t    full_speed_chats;
};
const LayoutCase kLayouts[] = {
    {"TP1", 8u}, {"TP2", 12u}, {"TP4", 16u}, {"TP8", 32u}, {"EP4", 16u}, {"EP8", 32u},
};
const std::vector<uint32_t> kPlannerStandIn{1u, 4u, 5u, 6u, 8u, 16u, 24u, 32u, 48u, 64u, 72u, 96u, 128u, 256u, 512u};

uint32_t smallest_bucket(const std::vector<uint32_t>& list, uint32_t rows) {
    const auto it = std::lower_bound(list.begin(), list.end(), rows);
    return it == list.end() ? 0u : *it;
}

// The core policy of a layout: its full speed chats, drafts 8 rows alone and 4 together, a 64 row prompt floor,
// the launch the smallest stand-in bucket holding every full speed chat at 4 rows plus the floor.
SchedConfig layout_config(const LayoutCase& layout, OverMode over) {
    SchedConfig c{};
    const uint32_t target = layout.full_speed_chats;
    c.chats               = ChatTargets{target, over};
    c.max_slots           = target + 4u;
    c.max_positions       = 16384u;
    c.max_launch_rows     = smallest_bucket(kPlannerStandIn, target * 4u + 64u);
    c.page_tokens         = 128u;
    c.pages_total         = (target + 2u) * 40u;
    c.verify_room         = 16u;
    c.pieces = PiecePolicy{c.max_launch_rows, 256u, 4u, 1024u, 64u, 0u, true, true, true, 64u, 8u};
    c.drafts = DraftRowPolicy{8u, 4u, target, 4092u, 2u, true};
    for (const uint32_t b : kPlannerStandIn) {
        if (b <= c.max_launch_rows) c.buckets.push_back(b);
    }
    c.zero_sync_max_chats = 8u;
    return c;
}

Scheduler seated(const SchedConfig& cfg, uint32_t chats, uint32_t prompt, uint32_t rows) {
    Scheduler s(cfg);
    for (uint32_t i = 0u; i < chats; ++i) s.admit(Request{i + 1u, prompt, 1000u, 0u, -1, prompt, rows});
    return s;
}

std::vector<uint32_t> rows_of(const StepPlan& p) {
    std::vector<uint32_t> out;
    for (const PlannedRow& d : p.decodes) out.push_back(d.rows);
    return out;
}

// BANZ_CORE_SCHED: off by default, shadow and on by name, anything else refused with the choices named.
void test_off_by_default() {
    const std::pair<const char*, Mode> fine[] = {
        {nullptr, Mode::kOff}, {"", Mode::kOff},        {"0", Mode::kOff}, {"off", Mode::kOff},
        {"shadow", Mode::kShadow}, {"1", Mode::kOn}, {"on", Mode::kOn},
    };
    for (const auto& [value, want] : fine) {
        if (value == nullptr) {
            unsetenv("BANZ_CORE_SCHED");
        } else {
            setenv("BANZ_CORE_SCHED", value, 1);
        }
        Mode        got = Mode::kOn;
        std::string err;
        check(mode_from_env(got, err) && got == want && err.empty(),
              std::string("BANZ_CORE_SCHED=") + (value == nullptr ? "(unset)" : value) + " parses");
    }
    setenv("BANZ_CORE_SCHED", "Shadow ", 1);
    Mode        got = Mode::kOn;
    std::string err;
    check(!mode_from_env(got, err) && err.find("off, shadow or on") != std::string::npos,
          "a misspelt BANZ_CORE_SCHED is refused and the choices are named");
    unsetenv("BANZ_CORE_SCHED");
}

void test_buckets() {
    SchedConfig cfg{};
    cfg.buckets = {4u, 8u, 12u, 16u};
    Scheduler      planned = seated(cfg, 3u, 4u, 1u);
    const StepPlan p       = planned.plan_step();
    check(p.rows == 3u && p.bucket == 4u && p.padded_rows == 1u && !p.fallback, "planner bucket holds 3 rows");
    check(planned.stats().fallback_count == 0u, "no fallback with a planner list");
    cfg.buckets.clear();
    Scheduler      bare = seated(cfg, 3u, 4u, 1u);
    const StepPlan q    = bare.plan_step();
    check(q.bucket == 4u && q.fallback && bare.stats().fallback_count == 1u, "missing list falls back and counts");
    cfg.buckets = {1u, 2u};
    Scheduler      over = seated(cfg, 3u, 4u, 1u);
    const StepPlan r    = over.plan_step();
    check(r.bucket == 3u && r.padded_rows == 0u && r.fallback, "rows past the largest bucket count as fallback");
}

void test_writer_beside_prompt() {
    SchedConfig cfg{};
    cfg.max_positions = 65536u;
    cfg.pieces        = PiecePolicy{4096u, 4096u, 4u, 1024u, 64u, 0u, true, false, true, 0u, 0u};
    Scheduler s = seated(cfg, 1u, 4u, 1u);
    s.admit(Request{9u, 20000u, 10u, 0u, -1, 0u, 1u});
    uint32_t steps = 0u;
    for (StepPlan p = s.plan_step(); !p.pieces.empty(); p = s.plan_step(), ++steps) {
        check(p.decodes.size() == 1u && p.decodes[0].req_id == 1u, "the writer writes beside every piece");
        check(p.pieces[0].len <= 4096u, "piece within the slice");
        s.commit_piece(p.pieces[0].slot, p.pieces[0].len);
        std::string err;
        check(s.commit_decode(p.decodes[0].slot, err), "the writer's planned row commits");
    }
    check(steps == 5u, "20000 tokens in 5 pieces of 4096");
    Scheduler stop(cfg);
    stop.admit(Request{1u, 316u, 10u, 0u, -1, 0u, 1u, 267u});
    const StepPlan a = stop.plan_step();
    stop.commit_piece(a.pieces[0].slot, a.pieces[0].len);
    const StepPlan b = stop.plan_step();
    check(a.pieces[0].len == 267u && b.pieces[0].len == 49u && b.pieces[0].final, "a piece ends at the stop once");
}

void test_drafts_per_chat() {
    SchedConfig cfg{};
    cfg.drafts = DraftRowPolicy{8u, 4u, 2u, 0u, 0u, true};
    Scheduler one = seated(cfg, 1u, 4u, 16u);
    check(rows_of(one.plan_step()) == std::vector<uint32_t>{8u}, "a lone drafting chat takes 8 rows");
    Scheduler two = seated(cfg, 2u, 4u, 16u);
    check(rows_of(two.plan_step()) == std::vector<uint32_t>{4u, 4u}, "two drafting chats take 4 rows each");
    two.set_draft_rows(0u, 1u);
    check(rows_of(two.plan_step()) == std::vector<uint32_t>{1u, 4u}, "drafts switched off for one chat only");
    Scheduler three = seated(cfg, 3u, 4u, 16u);
    check(rows_of(three.plan_step()) == std::vector<uint32_t>{1u, 1u, 1u}, "above batched_max nobody drafts");
}

void test_long_pair_rule() {
    SchedConfig cfg{};
    cfg.drafts = DraftRowPolicy{8u, 4u, 8u, 100u, 2u, true};
    Scheduler pair = seated(cfg, 2u, 200u, 16u);
    check(rows_of(pair.plan_step()) == std::vector<uint32_t>{4u, 4u}, "two long chats draft together");
    Scheduler three = seated(cfg, 3u, 200u, 16u);
    check(rows_of(three.plan_step()) == std::vector<uint32_t>{1u, 1u, 1u}, "three long chats write plain");
    Scheduler short3 = seated(cfg, 3u, 50u, 16u);
    check(rows_of(short3.plan_step()) == std::vector<uint32_t>{4u, 4u, 4u}, "three short chats draft together");
}

void test_over_target() {
    SchedConfig cfg{};
    cfg.chats     = ChatTargets{4u, OverMode::kShare};
    Scheduler   s = seated(cfg, 6u, 4u, 1u);
    std::set<uint64_t> wrote;
    for (int i = 0; i < 2; ++i) {
        const StepPlan p = s.plan_step();
        check(p.decodes.size() == 4u && p.shared_out == 2u, "share: 4 of 6 write a step");
        for (const PlannedRow& d : p.decodes) wrote.insert(d.req_id);
    }
    check(wrote.size() == 6u, "share: every chat wrote within 2 steps");
    cfg.chats     = ChatTargets{4u, OverMode::kWait};
    Scheduler   w = seated(cfg, 6u, 4u, 1u);
    check(w.active_count() == 4u && w.queued_count() == 2u, "wait: 2 chats queue");
    w.release(1u);
    const StepPlan p = w.plan_step();
    check(p.admitted.size() == 1u && p.admitted[0].req_id == 5u && p.admitted[0].slot == 1u, "wait: first in first");
}

// Review probe: a drafting chat keeping every row never writes past its reserved pages, the positions or its reply.
void test_rows_stay_inside_room() {
    SchedConfig cfg{};
    cfg.max_slots     = 2u;
    cfg.max_positions = 200u;
    cfg.page_tokens   = 128u;
    cfg.pages_total   = 2u;
    cfg.verify_room   = 16u;
    cfg.drafts        = DraftRowPolicy{8u, 4u, 0u, 0u, 0u, true};
    Scheduler      s(cfg);
    const uint32_t slot = s.admit(Request{1u, 100u, 10u, 0u, -1, 0u, 8u}).slot;
    StepPlan       p    = s.plan_step();
    s.commit_piece(slot, p.pieces[0].len);
    FinishKind f  = s.record_token(slot, false);
    bool       ok = true;
    for (int guard = 0; guard < 40 && f == FinishKind::kNone; ++guard) {
        p = s.plan_step();
        if (p.decodes.empty()) break;
        const PlannedRow d    = p.decodes[0];
        const uint32_t   left = 10u - s.chat(slot).output_tokens;
        ok = ok && d.rows <= left && d.position + int32_t(d.rows) <= 128 && d.position + int32_t(d.rows) <= 200;
        std::string err;
        for (uint32_t k = 0u; k < d.rows && f == FinishKind::kNone; ++k) {
            ok = ok && s.commit_decode(slot, err);
            f  = s.record_token(slot, false);
        }
    }
    check(ok && f == FinishKind::kLength && s.chat(slot).output_tokens == 10u,
          "rows stay inside pages, positions, reply");
}

// Second review: a chat whose prompt, reply and verify room need more pages than the pool holds is refused at
// admission with its reason, never seated on a capped reservation; one that fits exactly is seated.
void test_never_fits_refused() {
    SchedConfig cfg{};
    cfg.max_positions = 4096u;
    cfg.page_tokens   = 128u;
    cfg.pages_total   = 2u;
    Scheduler s(cfg);
    check(s.admit(Request{1u, 200u, 200u, 0u, -1, 0u, 8u}).status == AdmitStatus::kNeverFits,
          "prompt 200 and reply 200 in a pool of 256 tokens are refused");
    check(s.active_count() == 0u && s.queued_count() == 0u, "a refused chat is neither seated nor queued");
    check(s.admit(Request{2u, 128u, 128u, 0u, -1, 0u, 8u}).status == AdmitStatus::kOk, "256 tokens fit 256");
}

// A chat with its reply used up and not yet released gets no row: row room 0 plans nothing.
void test_no_room_no_row() {
    SchedConfig cfg{};
    Scheduler      s    = seated(cfg, 1u, 4u, 8u);
    const StepPlan none = s.plan_step();
    check(none.decodes.size() == 1u, "a writer with reply left gets a row");
    Scheduler one(cfg);
    one.admit(Request{1u, 4u, 1u, 0u, -1, 4u, 8u});
    const FinishKind f = one.record_token(0u, false);
    const StepPlan   p = one.plan_step();
    check(f == FinishKind::kLength && p.decodes.empty() && p.ending_chats == 1u, "a used up reply plans no row");
}

// Third review: a caller committing more tokens than the step planned is refused, the error naming the chat, the
// planned and the committed count; a writer left out of the step may commit nothing.
void test_commit_past_plan_refused() {
    SchedConfig cfg{};
    cfg.drafts     = DraftRowPolicy{4u, 4u, 0u, 0u, 0u, true};
    Scheduler   s  = seated(cfg, 1u, 4u, 8u);
    const auto  p  = s.plan_step();
    std::string err;
    bool        ok = p.decodes.size() == 1u && p.decodes[0].rows == 4u;
    for (uint32_t k = 0u; k < 4u && ok; ++k) {
        ok = s.commit_decode(0u, err) && s.record_token(0u, false) == FinishKind::kNone;
    }
    check(ok && err.empty(), "the planned 4 rows commit");
    check(!s.commit_decode(0u, err), "a fifth commit is refused");
    check(err.find("chat 1") != std::string::npos && err.find("planned 4") != std::string::npos &&
              err.find("committed 5") != std::string::npos,
          "the error names chat, planned and committed: " + err);
    SchedConfig two{};
    two.chats      = ChatTargets{1u, OverMode::kShare};
    Scheduler   t  = seated(two, 2u, 4u, 1u);
    const auto  q  = t.plan_step();
    const auto  out = q.decodes[0].slot == 0u ? 1u : 0u;
    err.clear();
    check(q.decodes.size() == 1u && !t.commit_decode(out, err) && !err.empty(), "a writer left out commits nothing");
}

// A length finish the caller drops is reported in every plan until the slot is released.
void test_length_reported_until_released() {
    SchedConfig cfg{};
    Scheduler   s(cfg);
    s.admit(Request{7u, 4u, 1u, 0u, -1, 4u, 1u});
    const FinishKind f = s.record_token(0u, false);
    const StepPlan   a = s.plan_step();
    const StepPlan   b = s.plan_step();
    const auto is_len  = [](const StepPlan& p) {
        return p.ended.size() == 1u && p.ended[0].slot == 0u && p.ended[0].req_id == 7u &&
               p.ended[0].kind == FinishKind::kLength;
    };
    check(f == FinishKind::kLength && is_len(a) && is_len(b), "the length finish is reported again");
    s.release(0u);
    check(s.plan_step().ended.empty(), "after release it is not reported");
}

// Step costs shaped like a 4 card layout's measured medians (rows, ms); between points linear.
const std::vector<StepCost> kCosts{{8u, 25.0}, {64u, 66.0}, {512u, 222.0}, {2048u, 484.0}};

SchedConfig time_config(double limit, uint32_t floor, uint32_t every) {
    SchedConfig cfg{};
    cfg.max_positions = 262144u;
    cfg.buckets       = {8u, 16u, 32u, 64u, 128u, 256u, 512u, 2048u};
    cfg.pieces        = PiecePolicy{2048u, 2048u, 0u, 0u, 0u, 2048u, false, true, true, 0u, 4u};
    cfg.drafts        = DraftRowPolicy{6u, 6u, 0u, 0u, 0u, true};
    cfg.time_share    = TimeShare{limit, floor, every, kCosts};
    return cfg;
}

// Share by time: beside 7 writers of 6 rows the piece fills the largest bucket inside the writers' step limit
// (256 rows at 133 ms under 150; 512 would take 222), a reader alone gets the full piece, the floor holds when no
// bucket fits, and full_piece_every alternates writing alone with full pieces.
void test_time_share() {
    Scheduler s = seated(time_config(150.0, 64u, 0u), 7u, 4u, 6u);
    s.admit(Request{99u, 160000u, 10u, 0u, -1, 0u, 1u});
    const StepPlan p = s.plan_step();
    check(p.decode_rows == 42u && p.piece_tokens == 214u && p.bucket == 256u, "piece fills 256 inside 150 ms");
    Scheduler alone(time_config(150.0, 64u, 0u));
    alone.admit(Request{1u, 160000u, 10u, 0u, -1, 0u, 1u});
    check(alone.plan_step().piece_tokens == 2048u, "a reader alone reads the full piece");
    Scheduler tight = seated(time_config(20.0, 64u, 0u), 7u, 4u, 6u);
    tight.admit(Request{99u, 160000u, 10u, 0u, -1, 0u, 1u});
    check(tight.plan_step().piece_tokens == 64u, "no bucket inside the limit: the reader floor");
    Scheduler alt = seated(time_config(0.0, 0u, 2u), 7u, 4u, 6u);
    alt.admit(Request{99u, 160000u, 10u, 0u, -1, 0u, 1u});
    std::vector<uint32_t> got;
    for (int i = 0; i < 4; ++i) got.push_back(alt.plan_step().piece_tokens);
    check(got == std::vector<uint32_t>{0u, 2048u, 0u, 2048u}, "writing alone, then a full piece, in turn");
}

// Coordinator ruling 12-23: a full piece every third step beside writers (a serve setting; the core default stays 0,
// a piece every step), a prompt of at most one piece goes at once (64 percent of live agent reads are that small),
// and the count starts again after a step without a reader.
// By default prompts read one after the other, the least left first: a 300 token prompt arriving after a 1,500
// token one is read whole in the first step of 1,000 tokens (round robin would give the first step to the long one).
// The first reading piece of each step of `s`, as the chat's request id, committing every piece; 0 for none.
uint64_t first_reader(Scheduler& s, double now_ms) {
    s.set_now_ms(now_ms);
    const StepPlan p = s.plan_step();
    for (const PlannedPiece& f : p.pieces) s.commit_piece(f.slot, f.len);
    return p.pieces.empty() ? 0u : p.pieces.front().req_id;
}

// Age limit by the caller's clock: a 1,000 token prompt seated at 0 and a 300 token one seated at 0.5 s; past 1 s
// the long one gets the first piece of every second step, the short one (not aged) the others.
void test_age_limit() {
    SchedConfig cfg{};
    cfg.pieces.solo_budget = cfg.pieces.concurrent_budget = 100u;
    cfg.pieces.age_limit_ms = 1000.0;
    Scheduler s(cfg);
    s.set_now_ms(0.0);
    s.admit(Request{1u, 1000u, 8u, 0u, -1, 0u, 1u});
    s.set_now_ms(500.0);
    s.admit(Request{2u, 300u, 8u, 0u, -1, 0u, 1u});
    std::vector<uint64_t> got;
    for (const double t : {600.0, 1200.0, 1300.0, 1400.0}) got.push_back(first_reader(s, t));
    check(got == std::vector<uint64_t>({2u, 1u, 2u, 1u}), "age limit: past 1 s the long prompt reads every second step");
}

// Prompts of equal length read one after the other as before, aged or not.
void test_age_limit_equal_lengths() {
    std::vector<uint64_t> order[2];
    for (int k = 0; k < 2; ++k) {
        SchedConfig cfg{};
        cfg.pieces.solo_budget = cfg.pieces.concurrent_budget = 200u;
        cfg.pieces.age_limit_ms = k == 0 ? 0.0 : 1000.0;
        Scheduler s(cfg);
        for (uint64_t r = 1u; r <= 3u; ++r) s.admit(Request{r, 500u, 8u, 0u, -1, 0u, 1u});
        for (int step = 0; step < 8; ++step) order[k].push_back(first_reader(s, 5000.0 + 100.0 * step));
    }
    check(order[0] == order[1] && order[0].front() == 1u, "age limit: equal prompts keep one after the other");
}

// The age limit from the replay sweep of the first token wait: 5 s, the same for every model.
void test_default_age_limit() { check(PiecePolicy{}.age_limit_ms == 5000.0, "default: age limit 5 s"); }

void test_default_one_after_other() {
    SchedConfig cfg{};
    cfg.pieces.solo_budget = cfg.pieces.concurrent_budget = 1000u;
    Scheduler s(cfg);
    s.admit(Request{1u, 1500u, 8u, 0u, -1, 0u, 1u});
    s.admit(Request{2u, 300u, 8u, 0u, -1, 0u, 1u});
    const StepPlan p     = s.plan_step();
    bool           short_read = false;
    for (const PlannedPiece& f : p.pieces) short_read = short_read || (f.req_id == 2u && f.final);
    check(PiecePolicy{}.shortest_first && short_read, "default: the shorter prompt is read first, whole");
}

void test_default_spacing() {
    check(TimeShare{}.full_piece_every == 0u, "the core default puts a piece beside writers every step");
    SchedConfig cfg = time_config(0.0, 0u, 0u);
    cfg.time_share  = TimeShare{};
    cfg.time_share.full_piece_every = 3u;
    Scheduler idle  = seated(cfg, 7u, 4u, 6u);
    idle.admit(Request{97u, 40000u, 10u, 0u, -1, 0u, 1u});
    idle.plan_step();
    uint32_t slot = 0u;
    idle.cancel(97u, &slot);
    idle.release(slot);
    idle.plan_step();
    idle.admit(Request{96u, 40000u, 10u, 0u, -1, 0u, 1u});
    std::vector<uint32_t> fresh;
    for (int i = 0; i < 3; ++i) fresh.push_back(idle.plan_step().piece_tokens);
    check(fresh == std::vector<uint32_t>{0u, 0u, 2048u}, "the count starts again after a step without a reader");
    Scheduler s     = seated(cfg, 7u, 4u, 6u);
    s.admit(Request{99u, 40000u, 10u, 0u, -1, 0u, 1u});
    std::vector<uint32_t> got;
    for (int i = 0; i < 6; ++i) got.push_back(s.plan_step().piece_tokens);
    check(got == std::vector<uint32_t>{0u, 0u, 2048u, 0u, 0u, 2048u}, "default: two writing steps, then a full piece");
    Scheduler short_one = seated(cfg, 7u, 4u, 6u);
    short_one.admit(Request{98u, 2000u, 10u, 0u, -1, 0u, 1u});
    check(short_one.plan_step().piece_tokens == 2000u, "default: a prompt of one piece goes at once");
}

// Fourth review: a timed share with neither a reader floor nor full pieces can give a reader nothing for ever, and
// a timed share needs step costs; both are refused when the config is built, with the reason.
void test_time_share_refused() {
    check(config_error(time_config(150.0, 0u, 0u)).find("reader_floor_rows") != std::string::npos,
          "time limit without floor or full pieces is refused");
    check(config_error(time_config(150.0, 64u, 0u)).empty() && config_error(time_config(150.0, 0u, 3u)).empty(),
          "a floor or full pieces make it valid");
    SchedConfig no_costs = time_config(150.0, 64u, 0u);
    no_costs.time_share.costs.clear();
    check(config_error(no_costs).find("costs") != std::string::npos, "a time limit without step costs is refused");
    bool threw = false;
    try {
        Scheduler s(time_config(150.0, 0u, 0u));
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "the scheduler refuses to start on it");
}

// The order is plan, commit, plan: a commit for the previous plan after the next one shared the chat out is refused
// with that reason.
void test_commit_after_next_plan_refused() {
    SchedConfig cfg{};
    cfg.chats       = ChatTargets{1u, OverMode::kShare};
    Scheduler   s   = seated(cfg, 2u, 4u, 1u);
    const auto  a   = s.plan_step();
    const auto  b   = s.plan_step();
    std::string err;
    const bool  ok  = s.commit_decode(a.decodes[0].slot, err);
    check(a.decodes[0].slot != b.decodes[0].slot && !ok && err.find("plan, commit, plan") != std::string::npos,
          "a stale commit names the order: " + err);
}

// 0 as the long cap is no cap (header); a launch cap below the writers drops none when no target is set.
void test_zero_caps() {
    SchedConfig cfg{};
    cfg.drafts = DraftRowPolicy{8u, 4u, 8u, 100u, 0u, true};
    Scheduler two = seated(cfg, 2u, 200u, 16u);
    check(rows_of(two.plan_step()) == std::vector<uint32_t>{4u, 4u}, "long cap 0 is no cap");
    SchedConfig wide{};
    wide.max_launch_rows = 4u;
    Scheduler      eight = seated(wide, 8u, 4u, 1u);
    const StepPlan p     = eight.plan_step();
    check(p.decodes.size() == 8u && p.shared_out == 0u, "no target: every writer planned beside a small launch");
}

void test_prompt_floor() {
    SchedConfig cfg{};
    cfg.max_slots       = 9u;
    cfg.chats           = ChatTargets{8u, OverMode::kShare};
    cfg.max_launch_rows = 16u;
    cfg.pieces          = PiecePolicy{16u, 16u, 0u, 0u, 0u, 0u, false, false, true, 8u, 0u};
    Scheduler s         = seated(cfg, 8u, 4u, 4u);
    s.admit(Request{99u, 100u, 10u, 0u, -1, 0u, 1u});
    const StepPlan p = s.plan_step();
    check(p.decode_rows == 8u && p.piece_tokens == 8u && p.rows == 16u, "drafts give way to the prompt floor");
}

SchedConfig piece_config(uint32_t solo, uint32_t conc) {
    SchedConfig cfg{};
    cfg.max_positions = 65536u;
    cfg.pieces        = PiecePolicy{solo, conc, 0u, 0u, 0u, 0u, true, false, true, 0u, 0u};
    return cfg;
}

// Keeps every piece and every planned row of `p` (one token a row, a first token after a final piece).
void keep_plan(Scheduler& s, const StepPlan& p) {
    std::string err;
    for (const PlannedPiece& f : p.pieces) {
        s.commit_piece(f.slot, f.len);
        if (f.final) s.record_token(f.slot, false);
    }
    for (const PlannedRow& d : p.decodes) {
        if (s.commit_decode(d.slot, err)) s.record_token(d.slot, false);
    }
}

// Pieces and writers in separate steps (an engine that launches a prompt piece and the writers apart, pieces first):
// a step reads alone after a step that wrote, then the writers write, the chat whose prompt just ended among them;
// with nobody writing the reads follow each other at the solo budget.
void test_split_steps() {
    SchedConfig cfg = piece_config(4096u, 1024u);
    cfg.split_steps = true;
    Scheduler s     = seated(cfg, 1u, 4u, 1u);
    s.admit(Request{9u, 1500u, 10u, 0u, -1, 0u, 1u});
    const StepPlan a = s.plan_step();
    keep_plan(s, a);
    check(a.decodes.empty() && a.pieces.size() == 1u && a.pieces[0].len == 1024u && a.writing_chats == 1u,
          "split: the first step reads alone, the slice beside one writer");
    const StepPlan b = s.plan_step();
    keep_plan(s, b);
    check(b.pieces.empty() && b.decodes.size() == 1u && b.decodes[0].req_id == 1u, "split: then the writer alone");
    const StepPlan c = s.plan_step();
    keep_plan(s, c);
    check(c.decodes.empty() && c.pieces.size() == 1u && c.pieces[0].len == 476u && c.pieces[0].final,
          "split: the last piece reads alone");
    const StepPlan d = s.plan_step();
    check(d.pieces.empty() && d.decodes.size() == 2u && d.decodes[1].req_id == 9u && d.decodes[1].position == 1500,
          "split: the chat whose prompt ended writes in the next step with the others");
    Scheduler alone(cfg);
    alone.admit(Request{1u, 5000u, 10u, 0u, -1, 0u, 1u});
    const StepPlan e = alone.plan_step();
    keep_plan(alone, e);
    const StepPlan f = alone.plan_step();
    check(e.pieces.size() == 1u && e.pieces[0].len == 4096u && f.pieces.size() == 1u && f.pieces[0].start == 4096u,
          "split: without writers the reads follow each other at the solo budget");
}

// At most one chat reads a step, round robin: three prompts read in turn.
void test_one_reader_a_step() {
    SchedConfig cfg        = piece_config(4096u, 4096u);
    cfg.pieces.max_readers = 1u;
    Scheduler s(cfg);
    for (uint64_t id = 1u; id <= 3u; ++id) s.admit(Request{id, 100u, 10u, 0u, -1, 0u, 1u});
    std::vector<uint64_t> order;
    for (int i = 0; i < 3; ++i) {
        const StepPlan p = s.plan_step();
        check(p.pieces.size() == 1u, "one reader: one piece a step");
        for (const PlannedPiece& f : p.pieces) order.push_back(f.req_id);
        keep_plan(s, p);
    }
    check(order == std::vector<uint64_t>{1u, 2u, 3u}, "one reader: the prompts read in turn");
}

using Pieces = std::vector<std::pair<uint64_t, uint32_t>>;

Pieces first_pieces(const SchedConfig& cfg, const std::vector<Request>& reqs) {
    Scheduler s(cfg);
    for (const Request& q : reqs) s.admit(q);
    Pieces out;
    for (const PlannedPiece& f : s.plan_step().pieces) out.emplace_back(f.req_id, f.len);
    return out;
}

// Whole prompts together: readers whose whole prompts left fit the budget read in one step (the first in order must
// fit, a later one that does not is passed over); a chat with its own piece cap reads alone; under two, one piece.
void test_whole_group() {
    SchedConfig cfg        = piece_config(4096u, 4096u);
    cfg.pieces.max_readers = 1u;
    cfg.pieces.whole_group = true;
    check(first_pieces(cfg, {Request{1u, 1000u, 9u}, Request{2u, 5000u, 9u}, Request{3u, 800u, 9u}}) ==
              Pieces{{1u, 1000u}, {3u, 800u}},
          "group: the two whole prompts that fit read together, the long one is passed over");
    check(first_pieces(cfg, {Request{1u, 5000u, 9u}, Request{2u, 100u, 9u}, Request{3u, 100u, 9u}}) ==
              Pieces{{1u, 4096u}},
          "group: the first does not fit, one piece");
    check(first_pieces(cfg, {Request{1u, 100u, 9u}, Request{2u, 100u, 9u, 64u}}) == Pieces{{1u, 100u}},
          "group: a chat with its own piece cap reads alone");
}

// The config line keys of these settings; a line without them keeps the defaults (the age limit 5 s).
void test_trace_keys() {
    namespace tr = banz::core::sched::trace;
    tr::Record r, bare;
    tr::parse_line("{\"ev\":\"config\",\"split\":1,\"max_readers\":1,\"whole_group\":1,\"age_ms\":0}", r);
    tr::parse_line("{\"ev\":\"config\"}", bare);
    const SchedConfig c = tr::config_from(r), d = tr::config_from(bare);
    check(c.split_steps && c.pieces.max_readers == 1u && c.pieces.whole_group && c.pieces.age_limit_ms == 0.0,
          "trace: split, max_readers, whole_group and age_ms are read");
    check(!d.split_steps && d.pieces.max_readers == 0u && !d.pieces.whole_group && d.pieces.age_limit_ms == 5000.0,
          "trace: without them the defaults stay");
}

// A follower that acts on the core's plan before the loop's is known: plan_next, then check_plan against the loop's
// plan line, answers as feeding that plan line does.
void test_plan_then_check() {
    namespace tr = banz::core::sched::trace;
    const auto rec = [](const std::string& line) {
        tr::Record r;
        tr::parse_line(line, r);
        return r;
    };
    const std::string good = "{\"ev\":\"plan\",\"dec\":[],\"pf\":[0,7,0,10,1,1]}";
    const std::string bad  = "{\"ev\":\"plan\",\"dec\":[],\"pf\":[0,7,0,9,0,1]}";
    for (const std::string& line : {good, bad}) {
        tr::Replayer rp(rec("{\"ev\":\"config\",\"max_slots\":2,\"full_piece_every\":0}"));
        rp.feed(rec("{\"ev\":\"arrive\",\"req\":7,\"prompt\":10,\"max\":5,\"aff\":-1,\"drafts\":1,\"status\":0}"));
        rp.feed(rec("{\"ev\":\"admitted\",\"req\":7,\"slot\":0}"));
        const size_t pieces = rp.plan_next().pieces.size();
        const std::string why = rp.check_plan(rec(line));
        check(pieces == 1u && why.empty() == (line == good), "plan then check: " + line + " gives '" + why + "'");
    }
}

// The loop's plan line of `p`, with `rows` as the loop's rows a chat (the core's when empty).
std::string plan_line(const StepPlan& p, std::vector<uint32_t> rows) {
    std::string dec, pf, rw;
    const auto  add = [](std::string& s, int64_t v) { s += (s.empty() ? "" : ",") + std::to_string(v); };
    if (rows.empty()) {
        for (const PlannedRow& d : p.decodes) rows.push_back(d.rows);
    }
    for (const PlannedRow& d : p.decodes) {
        for (const int64_t v : {int64_t(d.slot), int64_t(d.req_id), int64_t(d.position)}) add(dec, v);
    }
    for (const PlannedPiece& f : p.pieces) {
        for (const int64_t v : {int64_t(f.slot), int64_t(f.req_id), int64_t(f.start), int64_t(f.len),
                                int64_t(f.final ? 1 : 0), int64_t(f.needs_reset ? 1 : 0)}) {
            add(pf, v);
        }
    }
    for (const uint32_t v : rows) add(rw, v);
    return "{\"ev\":\"plan\",\"dec\":[" + dec + "],\"pf\":[" + pf + "],\"rows\":[" + rw + "]}";
}

// A filled step (two drafting writers growing into the paid bucket): shadow still compares each chat's rows. The loop
// may share the bucket out inside each writer's most (fewer rows, at least one a chat, at most the bucket in all),
// never more than the core's most for a chat.
void test_filled_step_rows() {
    namespace tr = banz::core::sched::trace;
    const auto rec = [](const std::string& line) {
        tr::Record r;
        tr::parse_line(line, r);
        return r;
    };
    tr::Replayer rp(rec("{\"ev\":\"config\",\"max_slots\":2,\"full_piece_every\":0,\"fill_buckets\":[8,16],"
                        "\"fill_lane_rows\":4,\"fill_max_writers\":4,\"fill_max_rows\":16}"));
    for (const int req : {1, 2}) {
        const std::string id = std::to_string(req), slot = std::to_string(req - 1);
        rp.feed(rec("{\"ev\":\"arrive\",\"req\":" + id + ",\"prompt\":4,\"max\":50,\"aff\":-1,\"drafts\":2,\"status\":0}"));
        rp.feed(rec("{\"ev\":\"admitted\",\"req\":" + id + ",\"slot\":" + slot + "}"));
    }
    for (int step = 0; step < 4; ++step) {
        const StepPlan p = rp.plan_next();
        if (p.fill_to != 0u) {
            const uint32_t most = p.decodes[0].rows;
            check(rp.check_plan(rec(plan_line(p, {}))).empty(), "filled step: the core's own rows are equal");
            rp.plan_next();
            check(rp.check_plan(rec(plan_line(p, {1u, p.decodes[1].rows}))).empty(),
                  "filled step: fewer rows inside the writer's most are the loop's share");
            rp.plan_next();
            check(rp.check_plan(rec(plan_line(p, {most + 1u, p.decodes[1].rows}))) == "rows a chat differ",
                  "filled step: a chat past the core's most differs");
            return;
        }
        check(rp.check_plan(rec(plan_line(p, {}))).empty(), "filled step: the steps before it are equal");
        for (const PlannedPiece& f : p.pieces) {
            rp.feed(rec("{\"ev\":\"piece\",\"slot\":" + std::to_string(f.slot) + ",\"n\":" + std::to_string(f.len) + "}"));
            if (f.final) rp.feed(rec("{\"ev\":\"token\",\"slot\":" + std::to_string(f.slot) + ",\"eos\":0,\"finish\":0}"));
        }
        for (const PlannedRow& d : p.decodes) {
            rp.feed(rec("{\"ev\":\"decode\",\"slot\":" + std::to_string(d.slot) + "}"));
            rp.feed(rec("{\"ev\":\"token\",\"slot\":" + std::to_string(d.slot) + ",\"eos\":0,\"finish\":0}"));
        }
    }
    check(false, "filled step: no step filled its bucket");
}

}  // namespace

namespace {

// One chat as the property test sees it, apart from the scheduler.
struct SimChat {
    uint64_t id         = 0u;
    uint32_t prompt     = 0u;
    uint32_t max        = 0u;
    uint32_t out        = 0u;
    uint32_t reserved   = 0u;  // tokens of the pages reserved at admission
    uint32_t prefilled  = 0u;
    int32_t  pos        = 0;
    uint64_t last_write = 0u;
    uint64_t last_piece = 0u;
    bool     done       = false;
};

// Chats come (about `count` live at a time, 3 x count in all), leave, end early and are cut off; every plan is
// checked against an independent ledger of who owns which slot and which rows.
class Fuzz {
public:
    Fuzz(const SchedConfig& cfg, uint32_t count, uint64_t seed) : cfg_(cfg), s_(cfg), rng_(seed), count_(count) {}

    std::string run();
    uint64_t    padded = 0u;
    uint64_t    bucket_rows = 0u;

private:
    uint32_t    pick(uint32_t lo, uint32_t hi) { return std::uniform_int_distribution<uint32_t>(lo, hi)(rng_); }
    bool        chance(double p) { return std::bernoulli_distribution(p)(rng_); }
    std::string arrive();
    void        cut_off();
    void        toggle_drafts();
    std::string take_admitted(const StepPlan& p);
    std::string check_plan(const StepPlan& p);
    std::string check_decode(const PlannedRow& d) const;
    std::string check_piece(const PlannedPiece& f) const;
    void        apply(const StepPlan& p);
    void        finish_if(uint32_t slot, FinishKind f);
    void        keep_token(uint32_t slot);
    uint32_t    reserved_tokens(uint32_t prompt, uint32_t max) const;
    std::string release_done();
    std::string check_progress() const;
    std::string tick();

    SchedConfig                 cfg_;
    Scheduler                   s_;
    std::mt19937_64             rng_;
    uint32_t                    count_   = 0u;
    uint32_t                    arrived_ = 0u;
    uint64_t                    now_     = 0u;
    bool                        overrun_ = false;
    std::map<uint32_t, SimChat> seated_;
    std::map<uint64_t, SimChat> queued_;
};

std::string Fuzz::arrive() {
    const uint32_t kind   = pick(0u, 9u);
    const uint32_t prompt = kind < 7u ? pick(1u, 600u) : (kind < 9u ? pick(600u, 6000u) : pick(4092u, 9000u));
    const uint32_t drafts[] = {1u, 4u, 8u, 16u};
    SimChat c{};
    c.id         = ++arrived_;
    c.prompt     = prompt;
    c.max        = pick(1u, 64u);
    c.reserved   = reserved_tokens(prompt, c.max);
    c.last_write = c.last_piece = now_;
    const AdmitResult a     = s_.admit(Request{c.id, prompt, c.max, 0u, -1, 0u, drafts[pick(0u, 3u)]});
    const bool        never = c.reserved > cfg_.pages_total * cfg_.page_tokens;
    if (never != (a.status == AdmitStatus::kNeverFits)) return never ? "a chat past the pool admitted" : "refused";
    if (never) return {};
    if (a.status == AdmitStatus::kOk) {
        if (seated_.count(a.slot) != 0u) return "admit gave a taken slot";
        seated_[a.slot] = c;
        return {};
    }
    if (a.status != AdmitStatus::kQueued) return "admit refused a chat";
    queued_[c.id] = c;
    return {};
}

void Fuzz::cut_off() {
    if (seated_.empty() || !chance(0.02)) return;
    auto it = std::next(seated_.begin(), long(pick(0u, uint32_t(seated_.size() - 1u))));
    if (!it->second.done && s_.cancel(it->second.id)) it->second.done = true;
    if (!queued_.empty() && chance(0.3) && s_.cancel(queued_.begin()->first)) queued_.erase(queued_.begin());
}

void Fuzz::toggle_drafts() {
    if (seated_.empty() || !chance(0.05)) return;
    const auto it = std::next(seated_.begin(), long(pick(0u, uint32_t(seated_.size() - 1u))));
    s_.set_draft_rows(it->first, chance(0.5) ? 1u : 16u);
}

std::string Fuzz::take_admitted(const StepPlan& p) {
    for (const Admitted& a : p.admitted) {
        const auto q = queued_.find(a.req_id);
        if (q == queued_.end() || seated_.count(a.slot) != 0u) return "queued chat seated twice or onto a taken slot";
        q->second.last_write = q->second.last_piece = now_;
        seated_[a.slot] = q->second;
        queued_.erase(q);
    }
    return {};
}

std::string Fuzz::check_decode(const PlannedRow& d) const {
    const auto it = seated_.find(d.slot);
    if (it == seated_.end() || it->second.id != d.req_id || it->second.done) return "decode row of a foreign chat";
    if (it->second.prefilled != it->second.prompt) return "decode row of a chat still reading";
    const SimChat& c = it->second;
    if (d.position != c.pos || d.rows == 0u) return "decode row at a wrong position";
    const uint32_t end = uint32_t(d.position) + d.rows;
    if (d.rows > c.max - c.out || end > cfg_.max_positions || end > c.reserved) return "rows past the chat's room";
    return {};
}

std::string Fuzz::check_piece(const PlannedPiece& f) const {
    const auto it = seated_.find(f.slot);
    if (it == seated_.end() || it->second.id != f.req_id || it->second.done) return "piece of a foreign chat";
    const SimChat& c = it->second;
    if (f.start != c.prefilled || f.len == 0u || f.start + f.len > c.prompt) return "piece rows overlap or skip";
    return f.final == (f.start + f.len == c.prompt) ? std::string{} : "final flag wrong";
}

std::string Fuzz::check_plan(const StepPlan& p) {
    std::set<uint32_t> slots;
    uint32_t           rows = 0u;
    for (const PlannedRow& d : p.decodes) {
        const std::string why = check_decode(d);
        if (!why.empty() || !slots.insert(d.slot).second) return why.empty() ? "a slot twice in a step" : why;
        rows += d.rows;
    }
    for (const PlannedPiece& f : p.pieces) {
        const std::string why = check_piece(f);
        if (!why.empty() || !slots.insert(f.slot).second) return why.empty() ? "a slot twice in a step" : why;
        rows += f.len;
    }
    if (rows != p.rows || rows > cfg_.max_launch_rows) return "rows miscounted or past the launch";
    if (cfg_.chats.target_max > 0u && p.decodes.size() > cfg_.chats.target_max) return "more writers than target";
    if (rows == 0u) return {};
    const uint32_t want = smallest_bucket(cfg_.buckets, rows);
    if (p.fallback || p.bucket != want || p.padded_rows != want - rows) return "padding above the bucket table";
    padded += p.padded_rows;
    bucket_rows += p.bucket;
    return {};
}

void Fuzz::finish_if(uint32_t slot, FinishKind f) {
    if (f != FinishKind::kNone) seated_[slot].done = true;
}

// One kept token of a writer, committed and counted as the serve loop does; the ledger checks the finish.
void Fuzz::keep_token(uint32_t slot) {
    SimChat&    c = seated_[slot];
    std::string err;
    if (!s_.commit_decode(slot, err)) overrun_ = true;
    ++c.pos;
    ++c.out;
    const FinishKind f = s_.record_token(slot, chance(0.02));
    if (f == FinishKind::kLength && c.out < c.max && uint32_t(c.pos) < cfg_.max_positions) overrun_ = true;
    if (c.out > c.max) overrun_ = true;
    finish_if(slot, f);
}

// Tokens of the pages a chat needs: prompt, reply and verify room inside the positions, whole pages, uncapped.
uint32_t Fuzz::reserved_tokens(uint32_t prompt, uint32_t max) const {
    const uint32_t want = std::min(prompt + max + cfg_.verify_room, cfg_.max_positions);
    return (want + cfg_.page_tokens - 1u) / cfg_.page_tokens * cfg_.page_tokens;
}

void Fuzz::apply(const StepPlan& p) {
    for (const PlannedRow& d : p.decodes) {
        SimChat& c = seated_[d.slot];
        c.last_write = now_;
        for (uint32_t kept = pick(1u, d.rows); kept > 0u && !c.done; --kept) keep_token(d.slot);
    }
    for (const PlannedPiece& f : p.pieces) {
        SimChat& c = seated_[f.slot];
        s_.commit_piece(f.slot, f.len);
        c.prefilled += f.len;
        c.last_piece = now_;
        if (!f.final) continue;
        c.pos        = int32_t(c.prompt);
        c.last_write = now_;
        ++c.out;
        finish_if(f.slot, s_.record_token(f.slot, chance(0.02)));
    }
}

std::string Fuzz::release_done() {
    for (auto it = seated_.begin(); it != seated_.end();) {
        if (!it->second.done) {
            ++it;
            continue;
        }
        if (!s_.release(it->first)) return "release of a seated chat failed";
        it = seated_.erase(it);
    }
    return {};
}

// No writer waits more than one round of the slots, no reader more than the piece wait plus one round, times n
// when pieces come every n-th step beside writers.
std::string Fuzz::check_progress() const {
    const uint64_t round = cfg_.max_slots + 2u;
    for (const auto& [slot, c] : seated_) {
        const bool     writing = c.prefilled == c.prompt;
        const uint64_t since   = now_ - (writing ? c.last_write : c.last_piece);
        const uint64_t spaced  = std::max<uint64_t>(cfg_.time_share.full_piece_every, 1u);  // pieces every n-th step
        const uint64_t bound   = writing ? round : spaced * (round + cfg_.pieces.max_piece_wait);
        if (since > bound) return "chat in slot " + std::to_string(slot) + " starved " + std::to_string(since);
    }
    return {};
}

std::string Fuzz::tick() {
    ++now_;
    cut_off();
    toggle_drafts();
    std::string why;
    if (arrived_ < 3u * count_ && seated_.size() + queued_.size() < count_ && chance(0.5)) why = arrive();
    const StepPlan p = s_.plan_step();
    if (why.empty()) why = take_admitted(p);
    if (why.empty()) why = check_plan(p);
    if (!why.empty()) return why;
    apply(p);
    if (overrun_) return "reply ended at a wrong token count";
    why = release_done();
    return why.empty() ? check_progress() : why;
}

std::string Fuzz::run() {
    for (uint32_t guard = 0u; guard < 400000u; ++guard) {
        if (arrived_ >= 3u * count_ && seated_.empty() && queued_.empty()) return {};
        const std::string why = tick();
        if (!why.empty()) return "tick " + std::to_string(now_) + ": " + why;
    }
    return "chats unfinished after 400000 steps";
}

// Every chat count of one layout and mode, 3 seeds each; the failures printed and counted.
uint32_t fuzz_counts(const LayoutCase& lc, const SchedConfig& cfg, const char* tag) {
    uint32_t bad = 0u;
    for (uint32_t count = 1u; count <= cfg.chats.target_max + 4u; ++count) {
        for (uint64_t seed = 0u; seed < 3u; ++seed) {
            Fuzz              f(cfg, count, seed * 1000u + count);
            const std::string why = f.run();
            if (!why.empty()) std::printf("  %s %s count %u seed %llu: %s\n", lc.name, tag, count,
                                          (unsigned long long)seed, why.c_str());
            bad += why.empty() ? 0u : 1u;
        }
    }
    return bad;
}

// The full pool of each layout, and a pool of 8 pages (1024 tokens) that many single chats cannot fit in.
void test_property_all_layouts() {
    for (const LayoutCase& lc : kLayouts) {
        for (const OverMode mode : {OverMode::kShare, OverMode::kWait}) {
            const std::string tag = mode == OverMode::kShare ? " share" : " wait";
            SchedConfig       cfg = layout_config(lc, mode);
            check(fuzz_counts(lc, cfg, tag.c_str()) == 0u, std::string("property ") + lc.name + tag);
            cfg.pages_total = 8u;
            check(fuzz_counts(lc, cfg, tag.c_str()) == 0u, std::string("property small pool ") + lc.name + tag);
            cfg             = layout_config(lc, mode);
            cfg.time_share  = TimeShare{40.0, 16u, 3u, kCosts};
            check(fuzz_counts(lc, cfg, tag.c_str()) == 0u, std::string("property time share ") + lc.name + tag);
        }
    }
}

// Write only step of `count` drafting chats on a layout: rows, bucket and padded share; every count must run.
void test_curve_all_counts() {
    for (const LayoutCase& lc : kLayouts) {
        const SchedConfig cfg    = layout_config(lc, OverMode::kShare);
        const uint32_t    target = cfg.chats.target_max;
        bool              ok     = true;
        for (uint32_t count = 1u; count <= target + 4u; ++count) {
            Scheduler      s = seated(cfg, count, 64u, 16u);
            const StepPlan p = s.plan_step();
            const uint32_t writers = std::min(count, target);
            ok = ok && p.decodes.size() == writers && p.shared_out == count - writers && !p.fallback;
            if (g_print) std::printf("CURVE %s chats=%u writers=%u rows=%u bucket=%u padded=%.1f%%\n", lc.name, count,
                                     writers, p.rows, p.bucket, 100.0 * p.padded_rows / std::max(p.bucket, 1u));
        }
        check(ok, std::string("every chat count runs on ") + lc.name);
    }
}

std::string read_file(const std::string& path) {
    std::ifstream      in(path);
    std::ostringstream os;
    os << in.rdbuf();
    return os.str();
}

// Three chats arriving together end their waits at 0.5, 2.5 and 4.4 s; two writers keep 10 tokens in a 1 s step
// beside a reader (5 a second each); tokens in a step without a reader and in the still open step count nothing.
void test_wait_meter() {
    WaitMeter m;
    for (uint64_t r = 1u; r <= 3u; ++r) m.arrive(r, 0.0);
    check(!m.first_token(9u, 10.0), "wait meter: an unknown chat has no wait");
    check(m.first_token(1u, 500.0) && !m.first_token(1u, 600.0), "wait meter: only the first token ends a wait");
    m.first_token(2u, 2500.0);
    m.first_token(3u, 4400.0);
    m.step(0.0, 2u, 1u);
    for (int i = 0; i < 10; ++i) m.writer_token();
    m.step(1000.0, 2u, 0u);
    for (int i = 0; i < 7; ++i) m.writer_token();
    m.step(2000.0, 2u, 1u);
    m.writer_token();
    check(m.summary() == "first_token_s first=0.50 middle=2.50 last=4.40 chats=3 writer_tok_s_while_reading=5.0",
          "wait meter: " + m.summary());
}

void test_no_model_names() {
    const char* files[]  = {"/engine/include/banz/core/scheduler.hpp", "/engine/src/core/scheduler.cpp",
                            "/engine/tests/test_core_scheduler.cpp", "/engine/include/banz/core/sched_trace.hpp",
                            "/engine/include/banz/core/sched_wait.hpp", "/engine/include/banz/core/sched_lines.hpp"};
    const char* names[]  = {"deep" "seek", "dsv" "4", "qw" "en", "gl" "m5", "gl" "m-", "ki" "mi", "lla" "ma",
                            "mt" "p", "dfl" "ash"};
    for (const char* f : files) {
        std::string text = read_file(std::string(BANZ_SCHED_SOURCE_DIR) + f);
        std::transform(text.begin(), text.end(), text.begin(), [](unsigned char ch) { return char(std::tolower(ch)); });
        bool clean = !text.empty();
        for (const char* n : names) clean = clean && text.find(n) == std::string::npos;
        check(clean, std::string("no model names in ") + f);
    }
}

}  // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) g_print = g_print || std::strcmp(argv[i], "--print") == 0;
    test_off_by_default();
    test_buckets();
    test_writer_beside_prompt();
    test_drafts_per_chat();
    test_long_pair_rule();
    test_over_target();
    test_rows_stay_inside_room();
    test_never_fits_refused();
    test_no_room_no_row();
    test_commit_past_plan_refused();
    test_length_reported_until_released();
    test_time_share();
    test_time_share_refused();
    test_default_spacing();
    test_default_one_after_other();
    test_default_age_limit();
    test_age_limit();
    test_age_limit_equal_lengths();
    test_commit_after_next_plan_refused();
    test_zero_caps();
    test_prompt_floor();
    test_split_steps();
    test_one_reader_a_step();
    test_whole_group();
    test_trace_keys();
    test_plan_then_check();
    test_filled_step_rows();
    test_property_all_layouts();
    test_curve_all_counts();
    test_wait_meter();
    test_no_model_names();
    std::printf("%s: %d passed, %d failed\n", g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
