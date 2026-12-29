// Records the schedules of today's DeepSeek batch scheduler (banz/core/serve/batch_sched.hpp) as JSONL traces and
// checks the core scheduler gives the same plans under the matching settings.
//   sched_dsv41_trace --record <dir>     writes dsv41_set<k>.jsonl, one seeded trace for each settings set
//   sched_dsv41_trace --compare <n>      replays n seeded traces (seed s uses settings set s mod 6) in memory
//   sched_dsv41_trace --ttft <qwen4 cfg> first token wait (first, middle, last chat) and writer speed under reading
//                                        orders, prompts arriving together or beside 7 writers, both models
//   sched_dsv41_trace --policy <rows>    reader share policies on the core scheduler under live settings: a new
//                                        chat's wait, the writers' tokens a second meanwhile, the time until all end
// The events follow the serve loop (banz_dsv41_serve.hpp BatchLoop::tick): releases and cancels, arrivals into a
// pending queue admitted in order, draft depths, plan_step(reserved_decode_rows, max_batch_rows), then the decode
// and prompt outputs.
#include "banz/core/serve/batch_sched.hpp"
#include "banz/core/serve/sched_events.hpp"
#include "banz/core/sched_trace.hpp"

#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace ds = banz::core::serve::sched;
namespace tr = banz::core::sched::trace;
namespace ev = banz::core::serve::core_events;

// One settings set: slots, positions, budgets, chunk cap, shortest first, launch rows, drafts beside prompts
// (BANZ_DSV41_MTP_PREFILL_GATE off), draft slot cap (BANZ_DSV41_MTP_MAX_SLOTS, 0 none).
struct Settings {
    uint32_t slots, positions, solo, conc, chunk;
    bool     srpf;
    uint32_t launch_rows;
    bool     drafts_beside;
    uint32_t mtp_max;
};
const Settings kSets[] = {
    {8u, 65536u, 2048u, 512u, 128u, true, 48u, false, 8u},  // BANZ_DSV41_SRPF default on, bucket 48, live draft cap
    {16u, 65536u, 2048u, 512u, 128u, true, 64u, true, 0u},
    {24u, 65536u, 2048u, 512u, 0u, false, 0u, true, 8u},
    {32u, 65536u, 2048u, 2048u, 0u, true, 96u, true, 0u},   // BANZ_DSV41_CONC_PREFILL_BUDGET=0
    {4u, 8192u, 256u, 64u, 0u, false, 16u, true, 2u},
    {32u, 4096u, 2048u, 512u, 128u, false, 128u, false, 8u},
    {16u, 65536u, 2048u, 512u, 128u, true, 8u, true, 8u},   // more slots than launch rows
    {32u, 16384u, 2048u, 2048u, 0u, false, 24u, true, 16u}, // more slots than launch rows, room often 0
};

ds::SchedConfig ds_config(const Settings& s) {
    ds::SchedConfig c{};
    c.max_slots                        = s.slots;
    c.max_positions                    = s.positions;
    c.solo_prefill_budget              = s.solo;
    c.concurrent_prefill_budget        = s.conc;
    c.max_slot_prefill_chunk           = s.chunk;
    c.shortest_remaining_prefill_first = s.srpf;
    return c;
}

ev::LoopSettings loop_of(const Settings& s) {
    ev::LoopSettings l{};
    l.launch_rows   = s.launch_rows;
    l.drafts_beside = s.drafts_beside;
    l.mtp_max       = s.mtp_max;
    return l;
}

std::string config_line(const Settings& s) { return ev::config_line(ds_config(s), loop_of(s)); }

banz::core::sched::SchedConfig core_config(const Settings& s) { return ev::core_config(ds_config(s), loop_of(s)); }

struct Pending {
    uint64_t id;
    uint32_t prompt, max, hint, resume;
    int32_t  aff;
};

// Drives ds::BatchScheduler like the serve loop and writes every event and plan as a line.
class Recorder {
public:
    Recorder(const Settings& s, uint64_t seed) : set_(s), rng_(seed), sched_(ds_config(s)) {}
    std::vector<std::string> run(uint32_t ticks);

private:
    uint32_t pick(uint32_t lo, uint32_t hi) { return std::uniform_int_distribution<uint32_t>(lo, hi)(rng_); }
    bool     chance(double p) { return std::bernoulli_distribution(p)(rng_); }
    void     emit(const std::string& line) { out_.push_back(line); }
    void     releases();
    void     cancels();
    void     arrivals();
    void     arrive_one();
    uint64_t any_active_id(uint64_t dflt) const;
    void     admit_pending();
    void     drafts();
    uint32_t draft_depth(uint32_t slot, uint32_t active, bool gate) const;
    uint32_t active_writers() const;
    bool     drafts_gated() const;
    uint32_t reserved_rows() const;
    void     plan_and_apply();
    bool     token(uint32_t slot);

    Settings                 set_;
    std::mt19937_64          rng_;
    ds::BatchScheduler       sched_;
    std::vector<std::string> out_;
    std::deque<Pending>      pending_;
    std::vector<uint32_t>    depth_ = std::vector<uint32_t>(32u, 0u);
    std::set<uint32_t>       to_release_;
    uint64_t                 next_id_ = 0u;
    bool                     arriving_ = true;
};

void Recorder::releases() {
    for (auto it = to_release_.begin(); it != to_release_.end();) {
        if (chance(0.3)) {  // some ended chats wait a step: the drain tail sees them
            ++it;
            continue;
        }
        sched_.release(*it);
        emit(ev::slot_line("release", *it));
        it = to_release_.erase(it);
    }
}

void Recorder::cancels() {
    if (!chance(0.03)) return;
    if (!pending_.empty() && chance(0.3)) {
        emit(ev::cancel_line(pending_.back().id, true));
        pending_.pop_back();
        return;
    }
    const uint64_t id     = chance(0.1) ? 999999u : pick(1u, uint32_t(next_id_ + 1u));
    const bool     queued = std::any_of(pending_.begin(), pending_.end(), [&](const Pending& p) { return p.id == id; });
    if (queued) return;
    uint32_t   slot = 0u;
    const bool ok   = sched_.cancel(id, &slot);
    emit(ev::cancel_line(id, ok));
    if (ok) to_release_.insert(slot);
}

void Recorder::arrive_one() {
    const uint32_t kind   = pick(0u, 19u);
    uint32_t       prompt = kind < 12u ? pick(1u, 300u) : pick(300u, std::min(20000u, set_.positions - 1u));
    uint32_t       max    = pick(1u, 200u);
    if (kind == 19u) prompt = chance(0.5) ? 0u : set_.positions + pick(0u, 10u);
    if (kind == 18u) max = 0u;
    Pending p{++next_id_, prompt, max, chance(0.1) ? pick(16u, 600u) : 0u, 0u,
              chance(0.1) ? int32_t(pick(0u, set_.slots - 1u)) : -1};
    if (chance(0.1) && prompt > 1u) p.resume = pick(0u, prompt);
    if (kind == 17u) p.id = any_active_id(p.id);
    const bool    dup = p.id != next_id_;
    ev::Arrival   a{p.id, p.prompt, p.max, p.hint, p.aff, p.resume, 0};
    const bool    invalid = prompt == 0u || max == 0u || prompt >= set_.positions || dup;
    if (!invalid) {
        emit(ev::arrive_line(a));
        pending_.push_back(p);
        return;
    }
    a.status = int(sched_.admit(p.id, p.prompt, p.max, p.hint, p.aff, nullptr, p.resume));
    emit(ev::arrive_line(a));
}

// The request id of the first seated chat (a duplicate arrival), else `dflt`.
uint64_t Recorder::any_active_id(uint64_t dflt) const {
    for (uint32_t s = 0u; s < set_.slots; ++s) {
        if (sched_.slot(s).state != ds::SlotState::kFree) return sched_.slot(s).req_id;
    }
    return dflt;
}

void Recorder::arrivals() {
    if (!arriving_) return;
    for (uint32_t n = chance(0.4) ? pick(1u, 3u) : 0u; n > 0u; --n) arrive_one();
}

void Recorder::admit_pending() {
    while (!pending_.empty()) {
        const Pending& p    = pending_.front();
        uint32_t       slot = 0u;
        const ds::AdmitStatus st = sched_.admit(p.id, p.prompt, p.max, p.hint, p.aff, &slot, p.resume);
        if (st != ds::AdmitStatus::kOk) return;
        emit(ev::admitted_line(p.id, slot));
        depth_[slot] = 0u;
        pending_.pop_front();
    }
}

void Recorder::drafts() {
    for (uint32_t s = 0u; s < set_.slots; ++s) {
        if (sched_.slot(s).state != ds::SlotState::kDecode || !chance(0.1)) continue;
        depth_[s] = pick(0u, 4u);
        emit(ev::drafts_line(s, depth_[s] + 1u));
    }
}

uint32_t Recorder::active_writers() const {
    uint32_t n = 0u;
    for (uint32_t s = 0u; s < set_.slots; ++s) {
        const ds::SlotInfo& i = sched_.slot(s);
        n += (i.state == ds::SlotState::kDecode && !i.cancelled && !i.eos_pending) ? 1u : 0u;
    }
    return n;
}

// serve.hpp:2219-2220: drafts stop while a prompt waits when the prefill gate is on.
bool Recorder::drafts_gated() const {
    return !set_.drafts_beside && sched_.count_state(ds::SlotState::kPrefill) > 0u;
}

// The serve loop's depth of a writing chat (serve.hpp:2225-2228 with SpecDecoder::depth, :699-709): 0 under the gate
// or above the draft slot cap, else the wanted depth (a seeded stand-in for choose_draft_depth) inside draft_room
// (:3058-3064: tokens left less one, positions ahead).
uint32_t Recorder::draft_depth(uint32_t slot, uint32_t active, bool gate) const {
    if (gate || (set_.mtp_max > 0u && active > set_.mtp_max)) return 0u;
    const ds::SlotInfo& i     = sched_.slot(slot);
    const uint32_t      pos   = uint32_t(i.last_pos + 1);
    const uint32_t      left  = i.max_tokens > i.output_tokens ? i.max_tokens - i.output_tokens : 0u;
    const uint32_t      ahead = set_.positions > pos + 1u ? set_.positions - pos - 1u : 0u;
    return std::min({depth_[slot], left > 0u ? left - 1u : 0u, ahead});
}

// serve.hpp BatchLoop::tick: 1 + depth for every writing chat when a launch cap is set.
uint32_t Recorder::reserved_rows() const {
    if (set_.launch_rows == 0u) return 0u;
    const uint32_t active = active_writers();
    const bool     gate   = drafts_gated();
    uint32_t       rows   = 0u;
    for (uint32_t s = 0u; s < set_.slots; ++s) {
        const ds::SlotInfo& i = sched_.slot(s);
        if (i.state != ds::SlotState::kDecode || i.cancelled || i.eos_pending) continue;
        rows += 1u + draft_depth(s, active, gate);
    }
    return rows;
}

// True when the chat ended with this token. A chat at its length is released at once, as serve.hpp:3413-3417 does
// (a used up reply has no row left); stops wait for releases() so the drain tail sees ending chats.
bool Recorder::token(uint32_t slot) {
    const bool           eos = chance(0.03);
    const ds::FinishKind f   = sched_.record_token(slot, eos);
    emit(ev::token_line(slot, eos, f));
    if (f == ds::FinishKind::kLength) {
        sched_.release(slot);
        emit(ev::slot_line("release", slot));
    } else if (f != ds::FinishKind::kNone) {
        to_release_.insert(slot);
    }
    return f != ds::FinishKind::kNone;
}

// serve.hpp apply_lane (:3326-3346): the anchor and every accepted draft, each committed and counted, until the chat
// ends. Accepted counts are seeded, 0 to depth.
void Recorder::plan_and_apply() {
    const uint32_t       active = active_writers();
    const bool           gate   = drafts_gated();
    const ds::StepPlan   p      = sched_.plan_step(reserved_rows(), set_.launch_rows);
    std::vector<int64_t> rows;
    for (const auto& d : p.decodes) rows.push_back(1 + int64_t(draft_depth(d.slot_id, active, gate)));
    emit(ev::plan_line(p, rows));
    for (size_t k = 0u; k < p.decodes.size(); ++k) {
        const uint32_t slot = p.decodes[k].slot_id;
        bool           done = false;
        for (uint32_t kept = 1u + pick(0u, uint32_t(rows[k] - 1)); kept > 0u && !done; --kept) {
            sched_.commit_decode(slot);
            emit(ev::slot_line("decode", slot));
            done = token(slot);
        }
    }
    for (const auto& f : p.prefills) {
        sched_.commit_prefill(f.slot_id, f.chunk_len);
        emit(ev::piece_line(f.slot_id, f.chunk_len));
        if (f.is_final_chunk) token(f.slot_id);
    }
}

std::vector<std::string> Recorder::run(uint32_t ticks) {
    emit(config_line(set_));
    for (uint32_t t = 0u; t < ticks; ++t) {
        arriving_ = t < ticks * 3u / 4u;
        releases();
        cancels();
        arrivals();
        admit_pending();
        drafts();
        plan_and_apply();
    }
    return out_;
}

std::string replay_lines(const std::vector<std::string>& lines) {
    std::vector<tr::Record> recs;
    for (const std::string& l : lines) {
        tr::Record r;
        if (!tr::parse_line(l, r)) return "unparsable line: " + l;
        recs.push_back(std::move(r));
    }
    return tr::replay(recs);
}

int record(const std::string& dir) {
    for (size_t k = 0u; k < std::size(kSets); ++k) {
        const std::string path = dir + "/dsv41_set" + std::to_string(k) + ".jsonl";
        std::ofstream     out(path);
        const auto        lines = Recorder(kSets[k], 7000u + k).run(600u);
        for (const std::string& l : lines) out << l << '\n';
        std::printf("wrote %s (%zu lines)\n", path.c_str(), lines.size());
    }
    return 0;
}

int compare(uint32_t seeds) {
    uint32_t bad = 0u, plans = 0u;
    for (uint32_t s = 0u; s < seeds; ++s) {
        const auto        lines = Recorder(kSets[s % std::size(kSets)], s).run(400u);
        const std::string why   = replay_lines(lines);
        for (const std::string& l : lines) plans += l.rfind("{\"ev\":\"plan\"", 0) == 0u ? 1u : 0u;
        if (!why.empty()) std::printf("seed %u set %zu: %s\n", s, size_t(s % std::size(kSets)), why.c_str());
        bad += why.empty() ? 0u : 1u;
    }
    std::printf("%s: %u of %u seeded traces equal (%u plans)\n", bad == 0u ? "PASS" : "FAIL", seeds - bad, seeds,
                plans);
    return bad == 0u ? 0 : 1;
}

// Live settings of 12-23 (deploy_dsv41.sh:183 --prefill-budget-tokens 8192, best_config.env: PREFILL_CHUNK 2048,
// MAX_BATCH_BUCKET 2048, CONC_PREFILL_BUDGET 0, SRPF 1, MTP_PREFILL_GATE 0; common.conf MAX_SEQS 8; 163,840 positions).
const Settings kLive{8u, 163840u, 8192u, 8192u, 2048u, true, 2048u, true, 8u};

// Median step ms by launch rows: PROF_SL tot= of the speed4-orch runner logs of 12-22 and 12-23 (Gaudi), points with
// 100 or more steps. Between points the line is an ESTIMATE.
const std::pair<uint32_t, double> kStepMs[] = {
    {6u, 24.7}, {12u, 42.6}, {18u, 51.7}, {24u, 57.6}, {30u, 69.3}, {36u, 63.3}, {42u, 65.6}, {48u, 65.9},
    {60u, 67.8}, {314u, 144.7}, {1477u, 529.4}, {2048u, 483.4},
};

double step_ms(uint32_t rows) {
    if (rows <= kStepMs[0].first) return kStepMs[0].second;
    for (size_t i = 1u; i < std::size(kStepMs); ++i) {
        const auto [r1, m1] = kStepMs[i];
        if (rows > r1) continue;
        const auto [r0, m0] = kStepMs[i - 1u];
        return m0 + (m1 - m0) * double(rows - r0) / double(r1 - r0);
    }
    const auto [r_last, m_last] = kStepMs[std::size(kStepMs) - 1u];
    return m_last * double(rows) / double(r_last);  // past the last point: the same ms a row (ESTIMATE)
}

struct Wait {
    bool     seated = false;
    bool     done   = false;
    uint32_t steps  = 0u;
    double   ms     = 0.0;
};

// Steps until the new chat's prompt is read; `step` plans one step and returns {rows, final piece of the new chat}.
template <typename Step>
Wait run_wait(Step step) {
    Wait w{true, false, 0u, 0.0};
    for (; w.steps < 20000u && !w.done; ++w.steps) {
        const auto [rows, final] = step();
        w.ms += step_ms(rows);
        w.done = final;
    }
    return w;
}

Wait wait_ds(const Settings& s, uint32_t writers, uint32_t rows, uint32_t prompt) {
    ds::BatchScheduler b(ds_config(s));
    for (uint32_t i = 0u; i < writers; ++i) b.admit(i + 1u, 64u, 1u << 20, 0u, -1, nullptr, 64u);
    if (b.admit(1000u, prompt, 16u, 0u, -1, nullptr, 0u) != ds::AdmitStatus::kOk) return Wait{};
    return run_wait([&]() {
        const ds::StepPlan p = b.plan_step(writers * rows, s.launch_rows);
        bool               final = false;
        for (const auto& d : p.decodes) b.commit_decode(d.slot_id);
        for (const auto& f : p.prefills) {
            b.commit_prefill(f.slot_id, f.chunk_len);
            final = final || (f.req_id == 1000u && f.is_final_chunk);
        }
        return std::pair<uint32_t, bool>{writers * rows + p.scheduled_prefill_tokens, final};
    });
}

// The core scheduler under the same settings; `share` above 0 is the reader share beside writers (slice and floor).
Wait wait_core(const Settings& s, uint32_t writers, uint32_t rows, uint32_t prompt, uint32_t share) {
    banz::core::sched::SchedConfig c = core_config(s);
    if (share > 0u) c.pieces.concurrent_budget = c.pieces.prompt_floor_rows = share;
    banz::core::sched::Scheduler k(c);
    for (uint32_t i = 0u; i < writers; ++i) k.admit({i + 1u, 64u, 1u << 20, 0u, -1, 64u, rows});
    if (k.admit({1000u, prompt, 16u, 0u, -1, 0u, 1u}).status != banz::core::sched::AdmitStatus::kOk) return Wait{};
    return run_wait([&]() {
        const banz::core::sched::StepPlan p = tr::step_once(k);
        bool final = false;
        for (const auto& f : p.pieces) final = final || (f.req_id == 1000u && f.final);
        return std::pair<uint32_t, bool>{p.rows, final};
    });
}

void print_wait(const char* name, const Wait& w) {
    if (!w.seated) {
        std::printf(" %s=no_slot", name);
    } else if (!w.done) {
        std::printf(" %s=starved", name);
    } else {
        std::printf(" %s=%u_steps/%.1f_s/%.0f_ms_a_step", name, w.steps, w.ms / 1000.0, w.ms / w.steps);
    }
}

// How long a new chat of 2,000, 40,000 and 160,000 tokens waits beside 0 to 8 writers of `rows` rows, today and with a
// reader share of `share` rows.
int wait_table(uint32_t launch_rows, uint32_t rows, uint32_t share) {
    Settings s    = kLive;
    s.launch_rows = launch_rows;
    for (uint32_t writers = 0u; writers <= s.slots; ++writers) {
        for (const uint32_t prompt : {2000u, 40000u, 160000u}) {
            std::printf("launch=%u writers=%u rows=%u prompt=%u writer_step=%.1f_ms", launch_rows, writers, rows,
                        prompt, writers > 0u ? step_ms(writers * rows) : 0.0);
            const Wait today = wait_ds(s, writers, rows, prompt);
            print_wait("today", today);
            const Wait same = wait_core(s, writers, rows, prompt, 0u);
            std::printf(" core_equal=%d", same.seated == today.seated && same.steps == today.steps ? 1 : 0);
            print_wait("share", wait_core(s, writers, rows, prompt, share));
            std::printf("\n");
        }
    }
    return 0;
}

namespace cs = banz::core::sched;

// Writers keep 3.32 tokens a step (GW_DSV41_1U_DRAFT_VALUE: code, 2.32 kept drafts of 5 plus the anchor, measured at
// 1 chat; the same rate is assumed at 4 and 7 chats and for both models). Every chat has 1,000 tokens left to write.
constexpr double   kTokensAStep = 3.32;
constexpr uint32_t kReply       = 1000u;
constexpr uint64_t kNewChat     = 1000u;  // new chats are kNewChat, kNewChat + 1, ...

struct Policy {
    const char*   name;
    uint32_t      conc;   // concurrent budget; 0 = today's (the solo budget)
    cs::TimeShare share;
};

struct Outcome {
    std::vector<double> ttft_ms;            // each new chat's prompt read, its first token out, in finishing order
    double              total_ms      = 0.0;  // every chat done
    uint64_t            writer_tokens = 0u;   // tokens the writers kept while a new chat read
    double              mixed_ms      = 0.0;  // time of the steps with writers beside a reading new chat
    bool                done          = false;  // every new chat read
    double              first_chat_ms = -1.0;   // the wait of the first new chat (kNewChat), -1 while unread
};

// `writers` chats writing at `rows` rows, then new chats of `prompts` tokens arriving together.
struct Load {
    uint32_t              writers;
    uint32_t              rows;
    std::vector<uint32_t> prompts;
    uint32_t              reply        = kReply;  // tokens each new chat writes
    uint32_t              stream_every = 0u;      // then a new chat of stream_prompt every n steps; 0 = none
    uint32_t              stream_prompt = 0u;
    uint32_t              stream_count  = 0u;
};

using StepMs = double (*)(uint32_t rows);

std::vector<cs::StepCost> live_costs() {
    std::vector<cs::StepCost> out;
    for (const auto& [rows, ms] : kStepMs) out.push_back(cs::StepCost{rows, ms});
    return out;
}

// Live settings and bucket list (best_config.env BANZ_DSV41_BUCKETS) under `pol`.
cs::SchedConfig policy_config(const Policy& pol) {
    cs::SchedConfig c = core_config(kLive);
    c.buckets         = {1u, 5u, 6u, 8u, 24u, 32u, 48u, 64u, 96u, 128u, 256u, 512u, 2048u};
    if (pol.conc > 0u) c.pieces.concurrent_budget = pol.conc;
    c.time_share = pol.share;
    return c;
}

// One run until every chat is done.
class Study {
public:
    Study(cs::SchedConfig cfg, StepMs ms, const Load& load)
        : k_(std::move(cfg)), ms_(ms), load_(load), left_(load.prompts.size()) {
        for (uint32_t i = 0u; i < load.writers; ++i) k_.admit({i + 1u, 64u, kReply, 0u, -1, 64u, load.rows});
        for (size_t i = 0u; i < load.prompts.size(); ++i) {
            arrive(load.prompts[i]);
        }
    }
    Outcome run();

private:
    void decode(const cs::PlannedRow& d);
    void piece(const cs::PlannedPiece& f);
    void arrive(uint32_t prompt) {
        k_.set_now_ms(out_.total_ms);
        arrived_ms_[next_id_] = out_.total_ms;
        k_.admit({next_id_++, prompt, load_.reply, 0u, -1, 0u, load_.rows});
    }

    cs::Scheduler         k_;
    StepMs                ms_;
    Load                  load_;
    uint64_t              next_id_ = kNewChat;
    std::map<uint64_t, double> arrived_ms_;
    size_t                left_;  // new chats still reading
    Outcome               out_{};
    std::vector<double>   carry_ = std::vector<double>(64u, 0.0);
    std::vector<uint32_t> ended_;
};

void Study::decode(const cs::PlannedRow& d) {
    carry_[d.slot] += kTokensAStep;
    const auto  n = std::min(uint32_t(carry_[d.slot]), d.rows);
    std::string err;
    carry_[d.slot] -= double(n);
    for (uint32_t i = 0u; i < n && k_.commit_decode(d.slot, err); ++i) {
        if (left_ > 0u && d.req_id < kNewChat) ++out_.writer_tokens;
        if (k_.record_token(d.slot, false) == cs::FinishKind::kNone) continue;
        ended_.push_back(d.slot);
        return;
    }
}

void Study::piece(const cs::PlannedPiece& f) {
    k_.commit_piece(f.slot, f.len);
    if (!f.final) return;
    if (f.req_id >= kNewChat) {
        const double wait = out_.total_ms - arrived_ms_[f.req_id];
        out_.ttft_ms.push_back(wait);
        if (f.req_id == kNewChat) out_.first_chat_ms = wait;
        out_.done = --left_ == 0u;
    }
    if (k_.record_token(f.slot, false) != cs::FinishKind::kNone) ended_.push_back(f.slot);
}

Outcome Study::run() {
    uint32_t streamed = 0u;
    for (uint32_t step = 0u; step < 400000u && (!k_.idle() || streamed < load_.stream_count); ++step) {
        if (load_.stream_every > 0u && streamed < load_.stream_count && step % load_.stream_every == 0u) {
            arrive(load_.stream_prompt);
            ++left_;
            ++streamed;
        }
        k_.set_now_ms(out_.total_ms);
        const cs::StepPlan p = k_.plan_step();
        for (const cs::Ended& e : p.ended) k_.release(e.slot);
        if (p.empty()) continue;
        const bool   writers = std::any_of(p.decodes.begin(), p.decodes.end(),
                                           [](const cs::PlannedRow& d) { return d.req_id < kNewChat; });
        const double ms      = ms_(p.rows);
        out_.total_ms += ms;
        if (writers && left_ > 0u) out_.mixed_ms += ms;
        for (const cs::PlannedRow& d : p.decodes) decode(d);
        for (const cs::PlannedPiece& f : p.pieces) piece(f);
        for (const uint32_t s : ended_) k_.release(s);
        ended_.clear();
    }
    return out_;
}

double writer_rate(const Outcome& o, uint32_t writers) {
    return o.mixed_ms > 0.0 ? o.writer_tokens / double(writers) / (o.mixed_ms / 1000.0) : 0.0;
}

const Policy kPolicies[] = {
    {"today", 0u, {}},
    {"conc512", 512u, {}},
    {"time150", 0u, {150.0, 64u, 0u, live_costs()}},
    {"time250", 0u, {250.0, 64u, 0u, live_costs()}},
    {"alternate", 0u, {0.0, 0u, 2u, live_costs()}},
    {"alternate3", 0u, {0.0, 0u, 3u, live_costs()}},
    {"alternate4", 0u, {0.0, 0u, 4u, live_costs()}},
    {"alt_time150", 0u, {150.0, 64u, 2u, live_costs()}},
};


// Every policy beside 1, 4 and 7 writers of `rows` rows for a new chat of 2,000, 40,000 and 160,000 tokens.
int policy_table(uint32_t rows) {
    for (const Policy& pol : kPolicies) {
        for (const uint32_t writers : {1u, 4u, 7u}) {
            for (const uint32_t prompt : {2000u, 40000u, 160000u}) {
                const Outcome o = Study(policy_config(pol), step_ms, Load{writers, rows, {prompt}}).run();
                std::printf("policy=%s writers=%u prompt=%u ttft_s=%.1f writer_tok_s=%.1f total_s=%.1f done=%d\n",
                            pol.name, writers, prompt, o.ttft_ms.empty() ? 0.0 : o.ttft_ms.front() / 1000.0,
                            writer_rate(o, writers), o.total_ms / 1000.0, o.done ? 1 : 0);
            }
        }
    }
    return 0;
}

// Qwen4 step ms by rows, an ESTIMATE until a measured curve exists: a line through 19.6 ms for a write step of 2
// chats at 4 rows (live 339 tok/s at 2 chats, 3.32 tokens a chat a step) and 510 ms for one 4,000 token prompt alone
// (owner run of 12-23: 8 chats of 4,000 tokens, first token after 0.51, 2.46 and 4.43 s).
double qwen4_ms(uint32_t rows) { return 18.6 + 0.12285 * double(rows); }

// Reading orders compared on each model's own settings; none of them is in the serve code.
struct Order {
    const char* name;
    void (*apply)(cs::SchedConfig& c);
};

// The step budget split over all reading prompts (BatchScheduler without SRPF, batch_sched.hpp:214).
void round_robin(cs::SchedConfig& c) {
    c.pieces.shortest_first = false;
    c.pieces.max_slot_piece = std::max(c.pieces.solo_budget / 8u, 1u);
}
// The whole budget to the chat with the least left until it is read: equal prompts read one after the other.
void one_after_other(cs::SchedConfig& c) {
    c.pieces.shortest_first = true;
    c.pieces.max_slot_piece = 0u;
}
void short_first(cs::SchedConfig& c) { c.pieces.shortest_first = true; }  // the model's piece cap kept
void every3(cs::SchedConfig& c) { c.time_share.full_piece_every = 3u; }
void one_after_other_n3(cs::SchedConfig& c) {
    one_after_other(c);
    every3(c);
}

const Order kOrders[] = {
    {"today", [](cs::SchedConfig&) {}}, {"round_robin", round_robin},     {"one_after_other", one_after_other},
    {"shortest_first", short_first},    {"read_n3", every3}, {"one_after_other_n3", one_after_other_n3},
};

struct Scene {
    const char* name;
    Load        load;
};

void ttft_rows(const char* model, const cs::SchedConfig& base, StepMs ms, const Scene& sc) {
    for (const Order& o : kOrders) {
        cs::SchedConfig c = base;
        o.apply(c);
        const Outcome r = Study(c, ms, sc.load).run();
        const auto    at = [&r](size_t i) { return i < r.ttft_ms.size() ? r.ttft_ms[i] / 1000.0 : -1.0; };
        const size_t  n  = r.ttft_ms.size();
        std::printf("model=%s scene=%s order=%s ttft_first_s=%.2f ttft_middle_s=%.2f ttft_last_s=%.2f "
                    "writer_tok_s=%.1f all_done_s=%.1f read=%zu/%zu\n",
                    model, sc.name, o.name, at(0u), at(n / 2u), at(n == 0u ? 0u : n - 1u),
                    writer_rate(r, sc.load.writers), r.total_ms / 1000.0, n, sc.load.prompts.size());
    }
}

// Starvation: a 160,000 token prompt first and short ones behind it (7 at once, or one every 2 steps). Shortest first
// must not hold the long one for ever and the short ones must not wait the long read (about 38 s on DeepSeek).
void aged8(cs::SchedConfig& c) {
    short_first(c);
    c.pieces.max_piece_wait = 8u;
}

const Order kStarveOrders[] = {
    {"shortest_first", short_first}, {"round_robin", round_robin}, {"shortest_first_aged8", aged8},
};

void starve_rows(const char* model, const cs::SchedConfig& base, StepMs ms) {
    const Scene scenes[] = {
        {"160000_then_7x2000", {0u, 4u, {160000u, 2000u, 2000u, 2000u, 2000u, 2000u, 2000u, 2000u}, 64u}},
        {"160000_with_2000_every_2_steps", {0u, 4u, {160000u}, 16u, 2u, 2000u, 400u}},
        {"160000_with_8192_every_step", {0u, 4u, {160000u}, 16u, 1u, 8192u, 400u}},
    };
    for (const Scene& sc : scenes) {
        for (const Order& o : kStarveOrders) {
            cs::SchedConfig c = base;
            o.apply(c);
            const Outcome r = Study(c, ms, sc.load).run();
            std::vector<double> shorts = r.ttft_ms;
            shorts.erase(std::remove(shorts.begin(), shorts.end(), r.first_chat_ms), shorts.end());
            std::sort(shorts.begin(), shorts.end());
            const auto at = [&shorts](size_t i) { return shorts.empty() ? -1.0 : shorts[i] / 1000.0; };
            std::printf("model=%s scene=%s order=%s long_wait_s=%.2f short_wait_s median=%.2f max=%.2f read=%zu "
                        "all_done_s=%.1f\n",
                        model, sc.name, o.name, r.first_chat_ms / 1000.0, at(shorts.size() / 2u),
                        at(shorts.empty() ? 0u : shorts.size() - 1u), r.ttft_ms.size(), r.total_ms / 1000.0);
        }
    }
    const Outcome alone = Study(base, ms, Load{0u, 4u, {160000u}, 64u}).run();
    std::printf("model=%s in_arrival_order_short_wait_s>=%.2f (the long read alone)\n", model,
                alone.first_chat_ms / 1000.0);
}

// The age limit sweep: X = 0 (plain shortest first), 1, 2, 5, 10, 20 and 40 s on three mixes; per X the worst wait
// of any chat and the short ones' median against plain shortest first. The pick is the X with the smallest worst
// wait over the mixes whose short median stays within 1.2 times plain shortest first on every mix.
struct Mix {
    const char* name;
    Load        load;
};

const Mix kAgeMixes[] = {
    {"160000_and_7x2000", {0u, 4u, {160000u, 2000u, 2000u, 2000u, 2000u, 2000u, 2000u, 2000u}, 64u}},
    {"32000_and_7x4000", {0u, 4u, {32000u, 4000u, 4000u, 4000u, 4000u, 4000u, 4000u, 4000u}, 64u}},
    {"160000_and_8192_every_step", {0u, 4u, {160000u}, 16u, 1u, 8192u, 400u}},
};

struct AgeResult {
    double worst_ms     = 0.0;
    double short_median = 0.0;
};

AgeResult age_run(cs::SchedConfig c, StepMs ms, const Load& load, double limit_ms) {
    short_first(c);
    c.pieces.age_limit_ms = limit_ms;
    const Outcome       r      = Study(c, ms, load).run();
    std::vector<double> shorts = r.ttft_ms;
    shorts.erase(std::remove(shorts.begin(), shorts.end(), r.first_chat_ms), shorts.end());
    std::sort(shorts.begin(), shorts.end());
    AgeResult out;
    out.worst_ms     = r.ttft_ms.empty() ? 0.0 : *std::max_element(r.ttft_ms.begin(), r.ttft_ms.end());
    out.short_median = shorts.empty() ? 0.0 : shorts[shorts.size() / 2u];
    return out;
}

// Prints every X and mix, then the pick for the model; returns the picked X in s (0 = none qualifies).
double age_sweep(const char* model, const cs::SchedConfig& base, StepMs ms) {
    double best_x = 0.0, best_worst = 0.0;
    for (const double x_s : {1.0, 2.0, 5.0, 10.0, 20.0, 40.0}) {
        bool   fits  = true;
        double worst = 0.0;
        for (const Mix& m : kAgeMixes) {
            const AgeResult plain = age_run(base, ms, m.load, 0.0);
            const AgeResult aged  = age_run(base, ms, m.load, x_s * 1000.0);
            fits  = fits && aged.short_median <= 1.2 * plain.short_median;
            worst = std::max(worst, aged.worst_ms);
            std::printf("model=%s age_limit_s=%.0f mix=%s worst_wait_s=%.2f (plain %.2f) short_median_s=%.2f "
                        "(plain %.2f)\n",
                        model, x_s, m.name, aged.worst_ms / 1000.0, plain.worst_ms / 1000.0,
                        aged.short_median / 1000.0, plain.short_median / 1000.0);
        }
        if (fits && (best_x == 0.0 || worst < best_worst)) best_x = x_s, best_worst = worst;
    }
    std::printf("model=%s pick age_limit_s=%.0f worst_wait_s=%.2f\n", model, best_x, best_worst / 1000.0);
    return best_x;
}

// The first token wait of new chats (first, middle, last) and the writers' speed meanwhile, for prompts arriving
// together and for one arriving while 7 chats write, under each reading order. DeepSeek: live settings and measured
// step times; Qwen4: the settings of `qwen4_cfg` (a recorded config line) and the estimated line above.
int ttft_table(const std::string& qwen4_cfg) {
    std::vector<tr::Record> recs;
    std::string             err;
    if (!tr::load(qwen4_cfg, recs, err) || recs.empty()) return (std::fprintf(stderr, "%s\n", err.c_str()), 2);
    const std::vector<uint32_t> mixed = {500u, 16000u, 2000u, 8000u, 1000u, 4000u, 6000u, 3000u};
    const Scene                 scenes[] = {
        {"8x4000_together", {0u, 4u, std::vector<uint32_t>(8u, 4000u)}},
        {"8_mixed_together", {0u, 4u, mixed}},
        {"4x4000_beside_4", {4u, 4u, std::vector<uint32_t>(4u, 4000u)}},
        {"40000_beside_7", {7u, 4u, {40000u}}},
        {"4000_beside_7", {7u, 4u, {4000u}}},
    };
    for (const Scene& sc : scenes) {
        ttft_rows("deepseek", policy_config(kPolicies[0]), step_ms, sc);
        ttft_rows("qwen4", tr::config_from(recs.front()), qwen4_ms, sc);
    }
    starve_rows("deepseek", policy_config(kPolicies[0]), step_ms);
    starve_rows("qwen4", tr::config_from(recs.front()), qwen4_ms);
    age_sweep("deepseek", policy_config(kPolicies[0]), step_ms);
    age_sweep("qwen4", tr::config_from(recs.front()), qwen4_ms);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--policy") == 0) {
        return policy_table(uint32_t(std::strtoul(argv[2], nullptr, 10)));
    }
    if (argc == 3 && std::strcmp(argv[1], "--ttft") == 0) return ttft_table(argv[2]);
    if (argc == 3 && std::strcmp(argv[1], "--record") == 0) return record(argv[2]);
    if (argc == 3 && std::strcmp(argv[1], "--compare") == 0) {
        return compare(uint32_t(std::strtoul(argv[2], nullptr, 10)));
    }
    if (argc == 5 && std::strcmp(argv[1], "--wait") == 0) {
        return wait_table(uint32_t(std::strtoul(argv[2], nullptr, 10)), uint32_t(std::strtoul(argv[3], nullptr, 10)),
                          uint32_t(std::strtoul(argv[4], nullptr, 10)));
    }
    std::fprintf(stderr, "usage: %s --record <dir> | --compare <seeds> | --wait <launch rows> <rows a chat> <share>"
                         " | --policy <rows a chat> | --ttft <qwen4 config jsonl>\n",
                 argv[0]);
    return 2;
}
