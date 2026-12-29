// test_dsv41_core_switch: BANZ_CORE_SCHED through the DeepSeek serve loop's own entry (BatchLoop::tick on a fake
// stepper, no card). Chats arrive, read in pieces, draft, get cancelled and finish under three settings sets:
//   off     no hooks: the reference run
//   shadow  the same frames and the same plan every step as off, no difference logged, and the run's trace replays
//           through the core scheduler like a recording
//   on      the core decides: under the loop's settings the same frames and plans as off with every step the core's;
//           under a core setting of its own (8 token pieces) the steps follow the core and every chat still gets
//           its tokens
// and a core setting that would starve a reader refuses the switch, so the start stops. Under on the loop launches
// the rows the core planned for each writer (a core without drafts: no writer drafts), and planted faults are named. In shadow the switch asks
// the core KV pool beside the core scheduler (banz/core/sched_pool_room.hpp) with 0 differences; a pool the core
// refuses leaves the switch running without it, with the reason.
// Planted faults between the loop and the switch (every 5th step's first writer dropped, run twice, or committed one
// step late) are each named.
#include "banz/core/serve/sched_switch.hpp"
#include "banz_dsv41_serve.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

namespace sv = banz::dsv41::serve;
namespace sw = banz::core::serve::core_switch;
namespace ev = banz::core::serve::core_events;
namespace cs = banz::core::sched;
namespace tr = banz::core::sched::trace;

constexpr size_t kVocab = 256u;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL %s\n", what.c_str());
    }
}

// Greedy target is token + 1.
class ChainStepper final : public sv::BatchStepper {
public:
    std::vector<uint32_t> launched;  // rows of every launch, in order

    uint32_t max_verify_depth() const override { return 5u; }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
    bool     reset_slot(uint32_t, std::string&) override { return true; }

    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& logits,
                    std::string&) override {
        launched.push_back(uint32_t(rows.size()));
        logits.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_logits) continue;
            logits[i].assign(kVocab, -5.0f);
            logits[i][size_t(rows[i].token + 1) % kVocab] = 10.0f;
        }
        return true;
    }
    bool step_batch_reduced(const std::vector<sv::BatchRow>& rows, uint32_t padded, bool,
                            std::vector<std::vector<float>>& logits, std::vector<int32_t>& greedy,
                            std::vector<sv::TopkRow>& topk, std::string& err) override {
        if (!step_batch(rows, padded, false, logits, err)) return false;
        greedy.assign(rows.size(), -1);
        topk.assign(rows.size(), sv::TopkRow{});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (rows[i].want_greedy) greedy[i] = (rows[i].token + 1) % int32_t(kVocab);
        }
        return true;
    }
};

// Drafts the true continuation, so every draft is kept.
class ChainDrafts final : public sv::DraftSource {
public:
    bool draft(uint32_t, int32_t, int32_t anchor, uint32_t depth, std::vector<int32_t>& out, std::string&) override {
        out.clear();
        for (uint32_t i = 1u; i <= depth; ++i) out.push_back((anchor + int32_t(i)) % int32_t(kVocab));
        return true;
    }
    bool commit(uint32_t, int32_t, uint32_t, std::string&) override { return true; }
};

struct Settings {
    const char* name;
    uint32_t    slots, positions, solo, conc, chunk;
    bool        srpf;
    uint32_t    launch_rows;
    bool        spec;
};

const Settings kSets[] = {
    {"pieces beside drafting writers, launch 24", 6u, 1024u, 64u, 16u, 32u, true, 24u, true},
    {"whole prompts, no launch cap, no drafts", 4u, 512u, 2048u, 512u, 0u, false, 0u, false},
    {"8 slots, concurrent equals solo, launch 48", 8u, 2048u, 128u, 128u, 64u, true, 48u, true},
};

banz::dsv41::sched::SchedConfig loop_config(const Settings& s) {
    banz::dsv41::sched::SchedConfig c{};
    c.max_slots                        = s.slots;
    c.max_positions                    = s.positions;
    c.solo_prefill_budget              = s.solo;
    c.concurrent_prefill_budget        = s.conc;
    c.max_slot_prefill_chunk           = s.chunk;
    c.shortest_remaining_prefill_first = s.srpf;
    return c;
}

// The loop's settings, with its bucket fill when it drafts (the runner's cst::loop_settings with its SpecDecoder).
ev::LoopSettings loop_settings(const Settings& s) {
    ev::LoopSettings l{};
    l.launch_rows = s.launch_rows;
    if (!s.spec) return l;
    ChainStepper          stepper;
    ChainDrafts           drafts;
    const sv::SpecDecoder spec(stepper, drafts, sv::mtp::parse_mtp_config("5"), sv::spec_switches());
    l.fill_buckets   = spec.decode_buckets();
    l.fill_lane_rows = 1u + spec.lane_max_drafts();
    return l;
}

// One line of the client's script: at `tick` send `line`.
struct Send {
    uint32_t    tick;
    std::string line;
};

std::string enqueue(uint64_t id, uint32_t prompt, uint32_t max_tokens, uint32_t seed) {
    std::string ids;
    for (uint32_t i = 0u; i < prompt; ++i) ids += (i ? "," : "") + std::to_string((i * 7u + seed * 13u) % 200u + 10u);
    return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + ids +
           "],\"max_tokens\":" + std::to_string(max_tokens) +
           ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0,\"min_p\":0.0,\"stop\":[],\"cached_prefix_tokens\":0" +
           ",\"prefix_block_hashes\":[],\"levers\":{}}";
}

// Three chats a slot arriving over the first 60 ticks, prompts of 1 to 400 tokens and replies of 1 to 40; with
// `cancel` one chat is cancelled at a seeded tick.
std::vector<Send> script(const Settings& s, uint64_t seed, bool cancel) {
    std::mt19937_64   rng(seed);
    const auto        pick = [&rng](uint32_t lo, uint32_t hi) {
        return std::uniform_int_distribution<uint32_t>(lo, hi)(rng);
    };
    std::vector<Send> out;
    const uint32_t    chats = s.slots * 3u;
    for (uint32_t c = 1u; c <= chats; ++c) {
        const uint32_t prompt = std::min(pick(1u, 400u), s.positions - 64u);
        out.push_back(Send{pick(0u, 60u), enqueue(c, prompt, pick(1u, 40u), uint32_t(seed) + c)});
    }
    if (cancel) {
        const uint32_t id = pick(1u, chats);
        out.push_back(Send{pick(5u, 80u), "{\"cmd\":\"cancel\",\"req_id\":" + std::to_string(id) +
                                              ",\"id\":" + std::to_string(id) + "}"});
    }
    return out;
}

std::string field(const std::string& f, const std::string& key) {
    const size_t at = f.find("\"" + key + "\":");
    if (at == std::string::npos) return "-";
    const size_t from = at + key.size() + 3u;
    return f.substr(from, f.find_first_of(",}", from) - from);
}

struct Run {
    std::vector<std::string>           events;  // event, chat, token and finish of every frame, timing left out
    std::vector<std::string>           plans;   // the plan each step ran
    std::map<std::string, std::string> tokens;  // every token of each chat, in order
    std::vector<uint32_t>              rows;    // rows of every launch
    uint32_t                           done        = 0u;
    uint32_t                           widest_piece = 0u;
};

void add_frame(Run& run, const std::string& f) {
    const std::string event = field(f, "event"), chat = field(f, "req_id"), tok = field(f, "tok");
    run.events.push_back(event + " " + chat + " " + tok + " " + field(f, "finish_reason"));
    if (tok != "-") run.tokens[chat] += tok + " ";
    run.done += event == "\"done\"" ? 1u : 0u;
}

Run serve(const Settings& s, const std::vector<Send>& sends, sv::SchedHooks* hooks, const char* mtp = "5") {
    Run                      run;
    std::vector<std::string> frames;
    sv::Wire                 wire([&frames](const std::string& l) { frames.push_back(l); });
    sv::Inbox                inbox(wire, true, false);
    ChainStepper             stepper;
    ChainDrafts              drafts;
    sv::BatchLoop            loop(stepper, wire, inbox, kVocab, loop_config(s));
    sv::SpecDecoder          spec(stepper, drafts, sv::mtp::parse_mtp_config(mtp), sv::spec_switches());
    if (s.launch_rows > 0u) loop.set_max_batch_rows(s.launch_rows);
    if (s.spec) loop.set_speculation(&spec);
    loop.set_sched_hooks(hooks);
    for (uint32_t tick = 0u; tick < 4000u; ++tick) {
        for (const Send& m : sends) {
            if (m.tick == tick) inbox.line(m.line);
        }
        if (!loop.tick()) break;
        if (!loop.last_plan().empty()) run.plans.push_back(ev::plan_line(loop.last_plan(), {}));
        for (const auto& p : loop.last_plan().prefills) run.widest_piece = std::max(run.widest_piece, p.chunk_len);
        if (tick > 80u && loop.scheduler().empty() && loop.pending_count() == 0u) break;
    }
    for (const std::string& f : frames) add_frame(run, f);
    run.rows = stepper.launched;
    return run;
}

// What the switch hears, with a planted fault: on every 5th step the first writer's rows and tokens are dropped,
// told twice, or told after the next plan.
enum class Plant : uint8_t { kDrop, kDouble, kLate };

class PlantedHooks final : public sv::SchedHooks {
public:
    PlantedHooks(sv::SchedHooks& to, Plant plant) : to_(to), plant_(plant) {}

    uint32_t planted() const { return planted_; }

    void on_admit(const sv::AdmitCall& c) override { to_.on_admit(c); }
    void on_cancel(uint64_t req, bool ok) override { to_.on_cancel(req, ok); }
    void on_release(uint32_t slot) override { to_.on_release(slot); }
    void on_piece(uint32_t slot, uint32_t tokens) override { to_.on_piece(slot, tokens); }
    void on_decode(uint32_t slot) override {
        tell(slot, [this, slot] { to_.on_decode(slot); });
    }
    void on_token(uint32_t slot, bool eos, banz::dsv41::sched::FinishKind finish) override {
        tell(slot, [this, slot, eos, finish] { to_.on_token(slot, eos, finish); });
    }
    banz::dsv41::sched::StepPlan on_plan(banz::dsv41::sched::StepPlan plan, const std::vector<sv::WriterRows>& w,
                                         const banz::dsv41::sched::BatchScheduler& table) override {
        const banz::dsv41::sched::StepPlan out = to_.on_plan(plan, w, table);
        for (const auto& call : held_) call();
        held_.clear();
        target_ = UINT32_MAX;
        if (++steps_ % 5u == 0u && !out.decodes.empty()) {
            target_ = out.decodes.front().slot_id;
            ++planted_;
        }
        return out;
    }

private:
    void tell(uint32_t slot, const std::function<void()>& call) {
        if (slot != target_) return call();
        if (plant_ == Plant::kLate) held_.push_back(call);
        if (plant_ != Plant::kDouble) return;
        call();
        call();
    }

    sv::SchedHooks&                    to_;
    Plant                              plant_;
    uint32_t                           target_  = UINT32_MAX;
    uint32_t                           steps_   = 0u;
    uint32_t                           planted_ = 0u;
    std::vector<std::function<void()>> held_;
};

std::unique_ptr<sw::CoreSwitch> make(cs::Mode mode, const Settings& s, std::vector<std::string>* log) {
    std::string err;
    auto        k = sw::CoreSwitch::create(mode, loop_config(s), loop_settings(s), err);
    check(k != nullptr && err.empty(), std::string(s.name) + ": the switch starts (" + err + ")");
    if (k != nullptr) k->set_log([log](const std::string& l) { log->push_back(l); });
    return k;
}

std::string first(const std::vector<std::string>& log) { return log.empty() ? std::string("none") : log.front(); }

// The pool copy of the shadow: 128 token pages of 3,200 B a token on `layout`, `tokens` 0 for every slot's room.
cs::PoolRoomSpec pool_spec(uint64_t tokens, banz::core::LayoutKey layout = {banz::core::LayoutKind::kTensor, 1u}) {
    cs::PoolRoomSpec p{};
    p.shape.page_tokens = 128u;
    p.shape.page_bytes  = 128u * 3200u;
    p.shape.kv_heads    = 1u;
    p.layout            = layout;
    p.pool_tokens       = tokens;
    return p;
}

std::string pool_line(const sw::CoreSwitch& k) {
    return k.pool_stats() != nullptr ? cs::report(*k.pool_stats()) : std::string("no pool copy");
}

void test_shadow_and_on(const Settings& s, uint64_t seed) {
    const std::string        tag   = std::string(s.name) + " seed " + std::to_string(seed);
    const std::vector<Send>  sends = script(s, seed, true);
    const Run                off   = serve(s, sends, nullptr);
    std::vector<std::string> log, trace;
    auto                     shadow = make(cs::Mode::kShadow, s, &log);
    if (shadow == nullptr) return;
    shadow->set_trace([&trace](const std::string& l) { trace.push_back(l); });
    std::string pool_err;
    check(shadow->attach_pool(pool_spec(0u), pool_err), tag + ": the pool copy starts (" + pool_err + ")");
    const Run seen = serve(s, sends, shadow.get());
    check(off.done > 0u && seen.events == off.events && seen.plans == off.plans,
          tag + ": shadow leaves every frame and plan as off (" + std::to_string(off.plans.size()) + " steps)");
    const cs::RoomStats* pool = shadow->pool_stats();
    check(pool != nullptr && pool->asks > 0u && pool->chats > 0u && pool->rows > 0u && pool->total() == 0u,
          tag + ": the pool copy is asked with 0 differences (" + pool_line(*shadow) + ")");
    check(shadow->report().find("pool: asks") != std::string::npos, tag + ": the report names the pool counts");
    check(shadow->plans() >= off.plans.size(), tag + ": shadow compared every step");
    check(shadow->waits().waits_ms().size() == off.tokens.size() && !shadow->report().empty(),
          tag + ": shadow measures the first token wait of every chat that got a token (" + shadow->report() + ")");
    check(shadow->differences() == 0u, tag + ": shadow logs no difference, first: " + first(log));
    std::vector<tr::Record> recs(trace.size());
    bool parsed = !trace.empty();
    for (size_t i = 0u; i < trace.size(); ++i) parsed = parsed && tr::parse_line(trace[i], recs[i]);
    const std::string replay = parsed ? tr::replay(recs) : "no trace";
    check(replay.empty(), tag + ": the shadow trace replays like a recording (" + replay + ")");
    log.clear();
    auto on = make(cs::Mode::kOn, s, &log);
    if (on == nullptr) return;
    const Run core = serve(s, sends, on.get());
    check(core.events == off.events && core.plans == off.plans, tag + ": on with the loop's settings runs as off");
    check(on->plans() > 0u && on->core_plans_run() == on->plans() && on->fall_backs() == 0u,
          tag + ": on runs the core's plan every step (" + std::to_string(on->core_plans_run()) + " of " +
              std::to_string(on->plans()) + "), first log: " + first(log));
}

// The core's own 8 token pieces where the loop reads 32: the steps follow the core, every chat ends with the tokens
// it gets under off.
void test_on_decides() {
    const Settings&         s     = kSets[0];
    const std::vector<Send> sends = script(s, 11u, false);
    const Run               off   = serve(s, sends, nullptr);
    cs::SchedConfig         cfg   = ev::core_config(loop_config(s), loop_settings(s));
    cfg.pieces.max_slot_piece     = 8u;
    std::string err;
    auto        on = sw::CoreSwitch::create(cs::Mode::kOn, cfg, ev::config_line(loop_config(s), loop_settings(s)), err);
    check(on != nullptr, "on decides: the switch starts (" + err + ")");
    if (on == nullptr) return;
    std::vector<std::string> log;
    on->set_log([&log](const std::string& l) { log.push_back(l); });
    const Run core = serve(s, sends, on.get());
    check(off.widest_piece > 8u && core.widest_piece == 8u,
          "on decides: pieces follow the core (widest " + std::to_string(core.widest_piece) + ", off " +
              std::to_string(off.widest_piece) + ")");
    check(on->differences() > 0u && on->fall_backs() == 0u && on->core_plans_run() == on->plans(),
          "on decides: the loop's other choice is logged, the core's plan runs every step, first log: " + first(log));
    check(core.done == off.done && core.done == s.slots * 3u && core.tokens == off.tokens,
          "on decides: all " + std::to_string(core.done) + " chats end with the tokens they get under off");
}

// The age limit through the switch: a 400 token prompt seated first, then a 64 token prompt (the whole step budget)
// every tick for 60 ticks, the clock 1 s a step. Off, shortest first reads the long one only after the stream; on,
// the core reads it first every second step once it has been seated 5 s, so its first token comes before the stream
// ends, and every short one still gets its token.
void test_on_ages_long_prompt() {
    const Settings    s{"age limit", 4u, 2048u, 64u, 64u, 0u, true, 0u, false};
    std::vector<Send> sends{Send{0u, enqueue(1u, 400u, 2u, 1u)}};
    for (uint32_t t = 1u; t <= 60u; ++t) sends.push_back(Send{t, enqueue(100u + t, 64u, 1u, 5u + t)});
    const auto long_before_stream_end = [](const Run& r) {
        size_t long_at = r.events.size(), last_short = 0u;
        for (size_t i = 0u; i < r.events.size(); ++i) {
            if (r.events[i].rfind("\"token\" 1 ", 0) == 0u && long_at == r.events.size()) long_at = i;
            if (r.events[i].rfind("\"done\" 160 ", 0) == 0u) last_short = i;
        }
        return long_at < last_short;
    };
    const Run                off = serve(s, sends, nullptr);
    std::vector<std::string> log;
    auto                     on = make(cs::Mode::kOn, s, &log);
    if (on == nullptr) return;
    double clock = 0.0;
    on->set_clock([&clock]() { return clock += 1000.0; });
    const Run core = serve(s, sends, on.get());
    check(!long_before_stream_end(off), "age limit: off, the long prompt waits for the whole stream");
    check(long_before_stream_end(core) && core.done == 61u && on->fall_backs() == 0u,
          "age limit: on, the long prompt reads before the stream ends and all 61 chats end (" +
              std::to_string(core.done) + "), first log: " + first(log));
}

// Each planted fault under shadow: the shadow must log a difference.
void test_planted() {
    const std::pair<const char*, Plant> plants[] = {
        {"dropped writer", Plant::kDrop}, {"doubled writer", Plant::kDouble}, {"writer one step late", Plant::kLate}};
    for (const auto& [name, plant] : plants) {
        std::vector<std::string> log;
        auto                     shadow = make(cs::Mode::kShadow, kSets[0], &log);
        if (shadow == nullptr) return;
        PlantedHooks hooks(*shadow, plant);
        serve(kSets[0], script(kSets[0], 2u, false), &hooks);
        const std::string what = std::string("planted ") + name + ": " + std::to_string(hooks.planted()) +
                                 " planted, " + std::to_string(shadow->differences()) + " differences, first: " +
                                 first(log);
        std::printf("%s\n", what.c_str());
        check(hooks.planted() > 0u && shadow->differences() > 0u, what);
    }
}

// A core that plans one row a writer (no drafts) where the loop drafts: under on no writer keeps more than one token
// a step, so the core logs no commit past its rows; shadow under the same core names the drafts.
void test_on_rows() {
    const Settings& s   = kSets[0];
    cs::SchedConfig cfg = ev::core_config(loop_config(s), loop_settings(s));
    cfg.drafts.rows_solo    = 1u;
    cfg.drafts.rows_batched = 1u;
    const std::string line  = ev::config_line(loop_config(s), loop_settings(s));
    const auto        run   = [&](cs::Mode mode, std::vector<std::string>& log) {
        std::string err;
        auto        k = sw::CoreSwitch::create(mode, cfg, line, err);
        check(k != nullptr, "core rows: the switch starts (" + err + ")");
        if (k == nullptr) return uint64_t(0);
        k->set_log([&log](const std::string& l) { log.push_back(l); });
        serve(s, script(s, 4u, false), k.get());
        uint64_t past = 0u;
        for (const std::string& l : log) past += l.find(" rows, committed ") != std::string::npos ? 1u : 0u;
        return past;
    };
    std::vector<std::string> shadow_log, on_log;
    const uint64_t           shadow_past = run(cs::Mode::kShadow, shadow_log);
    const uint64_t           on_past     = run(cs::Mode::kOn, on_log);
    check(shadow_past > 0u, "core rows: under shadow the loop drafts past the core's one row (" +
                                std::to_string(shadow_past) + " commits past)");
    check(on_past == 0u, "core rows: under on the loop launches the core's one row a writer (" +
                             std::to_string(on_past) + " commits past, first: " + first(on_log) + ")");
}

// Each planted fault under on, a plant per arm: the switch must log a difference or keep the loop's plan.
void test_on_planted() {
    const std::pair<const char*, Plant> plants[] = {
        {"dropped writer", Plant::kDrop}, {"doubled writer", Plant::kDouble}, {"writer one step late", Plant::kLate}};
    for (const auto& [name, plant] : plants) {
        std::vector<std::string> log;
        auto                     on = make(cs::Mode::kOn, kSets[0], &log);
        if (on == nullptr) return;
        PlantedHooks hooks(*on, plant);
        serve(kSets[0], script(kSets[0], 2u, false), &hooks);
        const std::string what = std::string("on, planted ") + name + ": " + std::to_string(hooks.planted()) +
                                 " planted, " + std::to_string(on->differences()) + " differences, first: " +
                                 first(log);
        std::printf("%s\n", what.c_str());
        check(hooks.planted() > 0u && on->differences() > 0u, what);
    }
}

// Bucket fill (live runs at 48 rows): 10 writers and nothing read, auto drafts of 3 each (40 rows) fill the paid 48
// row bucket. The fill must be the core's plan: shadow logs nothing, on launches the rows and tokens of off.
void test_bucket_fill() {
    const Settings    s{"bucket fill", 12u, 4096u, 64u, 64u, 0u, true, 0u, true};
    std::vector<Send> sends;
    for (uint64_t id = 1u; id <= 10u; ++id) sends.push_back(Send{0u, enqueue(id, 1u, 120u, uint32_t(id))});
    const Run      off    = serve(s, sends, nullptr, "auto");
    const uint32_t filled = uint32_t(std::count(off.rows.begin(), off.rows.end(), 48u));
    check(filled > 0u, "bucket fill: off launches 48 rows for 10 writers (" + std::to_string(filled) + " launches)");
    std::vector<std::string> log;
    auto                     shadow = make(cs::Mode::kShadow, s, &log);
    if (shadow == nullptr) return;
    serve(s, sends, shadow.get(), "auto");
    check(shadow->differences() == 0u, "bucket fill: the core plans the fill, shadow logs nothing (" +
                                           std::to_string(shadow->differences()) + ", first: " + first(log) + ")");
    log.clear();
    auto on = make(cs::Mode::kOn, s, &log);
    if (on == nullptr) return;
    const Run core = serve(s, sends, on.get(), "auto");
    check(core.rows == off.rows && core.events == off.events && core.plans == off.plans &&
              on->differences() == 0u && on->fall_backs() == 0u,
          "bucket fill: on launches the rows and tokens of off (" +
              std::to_string(std::count(core.rows.begin(), core.rows.end(), 48u)) + " launches of 48, first log: " +
              first(log) + ")");
}

void test_refusals() {
    const Settings& s = kSets[0];
    std::string     err = "stale";
    check(sw::CoreSwitch::create(cs::Mode::kOff, loop_config(s), loop_settings(s), err) == nullptr && err.empty(),
          "off: no switch and no error, the loop runs without hooks");
    cs::SchedConfig cfg = ev::core_config(loop_config(s), loop_settings(s));
    cfg.time_share      = cs::TimeShare{40.0, 0u, 0u, {{8u, 25.0}, {64u, 66.0}}};
    for (const cs::Mode mode : {cs::Mode::kShadow, cs::Mode::kOn}) {
        const auto k = sw::CoreSwitch::create(mode, cfg, "{}", err);
        check(k == nullptr && err.find("BANZ_CORE_SCHED refused") != std::string::npos &&
                  err.find("reader") != std::string::npos,
              "a timed share without reader floor or full pieces stops the start: " + err);
    }
}

// A pool below the owner's floor of four cards: the copy is refused with the reason at the start, the switch runs
// on without it and logs no difference.
void test_pool_refused() {
    const Settings&          s = kSets[0];
    std::vector<std::string> log;
    auto                     k = make(cs::Mode::kShadow, s, &log);
    if (k == nullptr) return;
    std::string err;
    check(!k->attach_pool(pool_spec(4096u, {banz::core::LayoutKind::kTensor, 4u}), err) &&
              err.find("1638400") != std::string::npos && k->pool_stats() == nullptr,
          "a pool below the floor of four cards is refused with the reason: " + err);
    const Run run = serve(s, script(s, 7u, false), k.get());
    check(run.done > 0u && k->differences() == 0u, "the switch runs on without the pool copy, first: " + first(log));
}

}  // namespace

int main() {
    for (const Settings& s : kSets) {
        for (const uint64_t seed : {1u, 2u, 3u}) test_shadow_and_on(s, seed);
    }
    test_on_decides();
    test_on_ages_long_prompt();
    test_planted();
    test_on_rows();
    test_on_planted();
    test_bucket_fill();
    test_refusals();
    test_pool_refused();
    std::printf("%s: %d checks, %d failed\n", g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
