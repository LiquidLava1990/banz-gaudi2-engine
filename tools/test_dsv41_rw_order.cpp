// test_dsv41_rw_order: BANZ_CORE_RW_ORDER through the real BatchLoop::tick on a fake card whose clock charges a
// piece 500 ms and a writing step 40 ms plus 2 ms a row. With the order on: no step carries prompt rows and writer
// rows together; every writer writes within 2 steps; no prompt waits more writing steps than the order's own k for
// that step; a prompt with at most one piece left (a short prompt, a prefix hit with few rows left, the last piece of
// a long prompt) reads after at most one writing step; a step of prompt rows alone is given no writer bucket; a
// prompt blocked on pages costs the writers no step; every chat ends (24 slots, 25 chats: the 25th waits for a slot);
// arrivals in the middle of k, a stop, a cancel and a length end between a piece and its writing steps; k forced 1 to
// 4 holds and is reached; one chat plans as with the order off; the order off plans every step as with no hook; a read
// step that finds no piece (a second scheduler holds every piece back for a while) still lets the writers write.

#include "banz_dsv41_serve.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace sv  = banz::dsv41::serve;
namespace sc  = banz::dsv41::sched;
namespace rh  = banz::dsv41::rw_hook;
namespace crw = banz::core::rw;

constexpr size_t   kVocab     = 256u;
constexpr uint32_t kPiece     = 2048u;
constexpr uint32_t kMaxTokens = 24u;

int    g_checks = 0;
int    g_fails  = 0;
double g_now    = 0.0;  // the fake card's clock, ms

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL %s\n", what.c_str());
    }
}

// Logits peak at token + 1 (never past the vocabulary); a step of more than 64 rows is a piece. `eos_slot` picks EOS
// once (a chat that stops), `pages_tight` keeps every new chat waiting for pages, `trunc_room` turns prefix reuse on.
class FakeCard final : public sv::BatchStepper {
public:
    int32_t  eos_slot    = -1;
    bool     pages_tight = false;
    uint32_t trunc_room  = 0u;
    uint32_t last_bucket = 0u;  // the padded bucket of the latest step

    bool reset_slot(uint32_t, std::string&) override { return true; }
    bool rollback_slot(uint32_t, std::span<const int32_t>, uint64_t, std::string&) override { return true; }
    uint32_t kv_pages_short(uint32_t) const override { return pages_tight ? 1u : 0u; }
    uint32_t max_prefix_truncate_room() const override { return trunc_room; }

    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t bucket, bool,
                    std::vector<std::vector<float>>& logits_out, std::string&) override {
        g_now += rows.size() > 64u ? 500.0 : 40.0 + 2.0 * double(rows.size());
        last_bucket = bucket;
        logits_out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_logits) continue;
            logits_out[i].assign(kVocab, 0.0f);
            const bool stop = int32_t(rows[i].slot_id) == eos_slot;
            logits_out[i][stop ? size_t(sv::kEosId) : size_t(rows[i].token + 1) % (kVocab - 8u) + 4u] = 10.0f;
            if (stop) eos_slot = -1;
        }
        return true;
    }

    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
};

std::vector<int32_t> prompt_ids(uint64_t id, uint32_t len) {
    std::vector<int32_t> ids(len);
    for (uint32_t i = 0u; i < len; ++i) ids[i] = int32_t(4u + (id * 7u + i) % 200u);
    return ids;
}

std::string enqueue(uint64_t id, const std::vector<int32_t>& prompt, uint32_t max_tokens, int32_t affinity) {
    std::string ids;
    for (size_t i = 0u; i < prompt.size(); ++i) ids += (i ? "," : "") + std::to_string(prompt[i]);
    return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + ids +
           "],\"max_tokens\":" + std::to_string(max_tokens) + ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0" +
           ",\"min_p\":0.0,\"stop\":[],\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}" +
           ",\"slot_affinity\":" + std::to_string(affinity) + "}";
}

struct Arrival {
    uint64_t             tick       = 0u;  // put in the inbox before this tick
    uint64_t             id         = 0u;
    std::vector<int32_t> ids;
    uint32_t             max_tokens = kMaxTokens;
    int32_t              affinity   = -1;
};

// Between a piece and its writing steps (the first step of prompt rows alone with a writer and a waiting prompt
// left): a writer stops (EOS) or the waiting prompt is cancelled.
enum class EndAfterPiece : uint8_t { kNone, kStopWriter, kCancelReader };

struct Scenario {
    std::vector<Arrival> arrivals;
    uint64_t             tight_until = 0u;  // ticks before it: every new chat waits for pages
    uint64_t             hold_from   = 0u;  // ticks from it to hold_until: a second scheduler holds every piece back
    uint64_t             hold_until  = 0u;
    uint32_t             trunc_room  = 0u;
    EndAfterPiece        end         = EndAfterPiece::kNone;
};

// A second scheduler on the loop's hook points that takes every piece out of the plan while `holding` (a read step
// then finds no piece); otherwise the plan is the loop's own.
class HoldPieces final : public sv::SchedHooks {
public:
    bool holding = false;

    void on_admit(const sv::AdmitCall&) override {}
    void on_cancel(uint64_t, bool) override {}
    void on_release(uint32_t) override {}
    void on_decode(uint32_t) override {}
    void on_piece(uint32_t, uint32_t) override {}
    void on_token(uint32_t, bool, sc::FinishKind) override {}
    sc::StepPlan on_plan(sc::StepPlan plan, const std::vector<sv::WriterRows>&, const sc::BatchScheduler&) override {
        if (holding) {
            plan.prefills.clear();
            plan.scheduled_prefill_tokens = 0u;
        }
        return plan;
    }
};

struct Run {
    std::vector<std::pair<size_t, uint32_t>> plans;  // writers and prompt rows of each step
    std::map<uint64_t, uint32_t>             rows_read;  // prompt rows each chat read
    uint32_t done              = 0u;  // terminal frames (done or cancelled)
    uint32_t mixed             = 0u;  // steps with prompt rows and writer rows together
    uint32_t max_writer_wait   = 0u;  // most steps in a row a writer sat out
    uint32_t max_read_wait     = 0u;  // most writing steps in a row while a prompt waited
    uint32_t over_k            = 0u;  // writing steps past the order's own k while a prompt waited
    uint32_t max_short_wait    = 0u;  // most writing steps in a row while a prompt with one piece left waited
    uint32_t piece_bucket_bad  = 0u;  // steps of prompt rows alone given a writer bucket
    uint32_t idle_with_writers = 0u;  // ticks with writers and no step
    bool     fired             = false;
    bool     stopped           = false;
    bool     cancelled         = false;
    bool     ok                = true;
};

// What held before a step: its writers, whether a prompt (one with at most one piece left) waited, the order's k.
struct Before {
    std::vector<bool> writers;
    bool              any_writer   = false;
    bool              waited       = false;
    bool              short_waited = false;
    uint32_t          k            = 0u;
};

struct Waits {
    std::vector<uint32_t> writer_out;
    uint32_t              read_out  = 0u;
    uint32_t              short_out = 0u;
};

bool reading(const sc::SlotInfo& c) {
    return c.state == sc::SlotState::kPrefill && !c.cancelled && c.prefilled < c.prompt_len;
}

Before before_step(const sc::BatchScheduler& s, const rh::Hook* hook) {
    Before b;
    b.writers.assign(s.max_slots(), false);
    for (uint32_t i = 0u; i < s.max_slots(); ++i) {
        const sc::SlotInfo& c = s.slot(i);
        b.writers[i]          = c.state == sc::SlotState::kDecode && !c.cancelled && !c.eos_pending;
        b.any_writer          = b.any_writer || b.writers[i];
        b.waited              = b.waited || reading(c);
        b.short_waited        = b.short_waited || (reading(c) && c.prompt_len - c.prefilled <= kPiece);
    }
    if (hook != nullptr) b.k = hook->order().k_for(rh::inputs_of(s, kPiece));
    return b;
}

bool planned(const sc::StepPlan& p, uint32_t sid) {
    const auto is_sid = [sid](const sc::ScheduledDecode& d) { return d.slot_id == sid; };
    return std::any_of(p.decodes.begin(), p.decodes.end(), is_sid);
}

void note_waits(const sc::StepPlan& p, const Before& b, bool hooked, Waits& w, Run& r) {
    w.writer_out.resize(b.writers.size(), 0u);
    for (uint32_t sid = 0u; sid < b.writers.size(); ++sid) {
        w.writer_out[sid] = (b.writers[sid] && !planned(p, sid)) ? w.writer_out[sid] + 1u : 0u;
        r.max_writer_wait = std::max(r.max_writer_wait, w.writer_out[sid]);
    }
    const bool no_piece = !p.empty() && p.prefills.empty();
    w.read_out          = (b.waited && no_piece) ? w.read_out + 1u : 0u;
    r.max_read_wait     = std::max(r.max_read_wait, w.read_out);
    r.over_k += (hooked && b.waited && no_piece && w.read_out > b.k) ? 1u : 0u;
    w.short_out      = (b.short_waited && no_piece) ? w.short_out + 1u : 0u;
    r.max_short_wait = std::max(r.max_short_wait, w.short_out);
}

void note_step(const sc::StepPlan& p, const Before& b, uint32_t bucket, bool hooked, Waits& w, Run& r) {
    r.plans.emplace_back(p.decodes.size(), p.scheduled_prefill_tokens);
    r.mixed += (!p.decodes.empty() && !p.prefills.empty()) ? 1u : 0u;
    r.idle_with_writers += (p.empty() && b.any_writer) ? 1u : 0u;
    r.piece_bucket_bad += (p.decodes.empty() && !p.prefills.empty() && bucket != 0u) ? 1u : 0u;
    for (const sc::ScheduledPrefill& pf : p.prefills) r.rows_read[pf.req_id] += pf.chunk_len;
    note_waits(p, b, hooked, w, r);
}

// After a step of prompt rows alone with a writer and a waiting prompt left: a writer stops or the prompt is
// cancelled (once a run).
void end_after_piece(EndAfterPiece end, const sv::BatchLoop& loop, sv::Inbox& inbox, FakeCard& card, Run& r) {
    const sc::StepPlan& p = loop.last_plan();
    if (end == EndAfterPiece::kNone || r.fired || !p.decodes.empty() || p.prefills.empty()) return;
    const sc::BatchScheduler& s      = loop.scheduler();
    int32_t                   writer = -1;
    int64_t                   reader = -1;
    for (uint32_t i = 0u; i < s.max_slots(); ++i) {
        if (s.slot(i).state == sc::SlotState::kDecode && !s.slot(i).cancelled) writer = int32_t(i);
        if (reading(s.slot(i))) reader = int64_t(s.slot(i).req_id);
    }
    if (writer < 0 || reader < 0) return;
    r.fired = true;
    if (end == EndAfterPiece::kStopWriter) card.eos_slot = writer;
    if (end == EndAfterPiece::kCancelReader) {
        inbox.line("{\"cmd\":\"cancel\",\"req_id\":" + std::to_string(reader) + ",\"id\":" + std::to_string(reader) + "}");
    }
}

void count_ends(const std::vector<std::string>& frames, Run& r) {
    for (const std::string& f : frames) {
        const bool cancel = f.find("cancel") != std::string::npos;
        const bool done   = f.find("\"event\":\"done\"") != std::string::npos;
        r.done += (cancel || done) ? 1u : 0u;
        r.cancelled = r.cancelled || cancel;
        r.stopped   = r.stopped || (done && f.find("\"stop\"") != std::string::npos);
    }
}

Run run(const Scenario& sn, const crw::Rule* rule, bool hook_off = false) {
    std::vector<std::string> frames;
    sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                inbox(wire, true, false);
    FakeCard                 card;
    card.trunc_room = sn.trunc_room;
    sc::SchedConfig cfg{};
    cfg.max_slots                 = 24u;
    cfg.max_positions             = 8192u;
    cfg.concurrent_prefill_budget = 8192u;  // live: a piece is the launch room left by the writers
    sv::BatchLoop loop(card, wire, inbox, kVocab, cfg);
    loop.set_max_batch_rows(kPiece);
    std::unique_ptr<rh::Hook> hook;
    if (rule != nullptr || hook_off) hook = std::make_unique<rh::Hook>(rule ? *rule : crw::Rule{}, [] { return g_now; });
    loop.set_rw_order(hook.get());
    HoldPieces holder;
    if (sn.hold_until > sn.hold_from) loop.set_sched_hooks(&holder);
    Run   r;
    Waits w;
    for (uint64_t t = 0u; t < 20000u; ++t) {
        for (const Arrival& a : sn.arrivals) {
            if (a.tick == t) inbox.line(enqueue(a.id, a.ids, a.max_tokens, a.affinity));
        }
        card.pages_tight = t < sn.tight_until;
        holder.holding   = t >= sn.hold_from && t < sn.hold_until;
        const Before b   = before_step(loop.scheduler(), hook.get());
        card.last_bucket = 0u;
        if (!loop.tick()) return (r.ok = false, r);
        note_step(loop.last_plan(), b, card.last_bucket, rule != nullptr, w, r);
        end_after_piece(sn.end, loop, inbox, card, r);
        const bool more = std::any_of(sn.arrivals.begin(), sn.arrivals.end(), [t](const Arrival& a) { return a.tick > t; });
        const bool held = t < sn.tight_until || t < sn.hold_until;
        if (!more && !held && loop.scheduler().empty() && loop.pending_count() == 0u) break;
    }
    count_ends(frames, r);
    return r;
}

// Prompts of 3,000 to 6,500 tokens arriving at once (chats end their prompts at different steps, as on cards).
Scenario at_once(uint32_t chats) {
    Scenario sn;
    for (uint64_t id = 1u; id <= chats; ++id) sn.arrivals.push_back({0u, id, prompt_ids(id, 3000u + 700u * uint32_t(id % 6u))});
    return sn;
}

// Four chats writing long replies from short prompts (ids 2 to 5), arriving at tick 0.
Scenario with_writers() {
    Scenario sn;
    for (uint64_t id = 2u; id <= 5u; ++id) sn.arrivals.push_back({0u, id, prompt_ids(id, 300u), 200u});
    return sn;
}

crw::Rule on_rule(uint32_t k_fixed = 0u) {
    crw::Rule r{};
    r.on      = true;
    r.k_fixed = k_fixed;
    return r;
}

std::string at(uint32_t chats, const std::string& arm) { return arm + " at " + std::to_string(chats) + " chats"; }

void check_on(const Run& r, uint32_t chats, const std::string& arm) {
    const std::string tag = at(chats, arm);
    check(r.ok && r.done == chats, tag + ": every chat ends (" + std::to_string(r.done) + " ends)");
    check(r.mixed == 0u, tag + ": no step mixes prompt rows and writer rows (" + std::to_string(r.mixed) + ")");
    check(r.max_writer_wait <= 1u, tag + ": every writer writes within 2 steps (sat out " +
                                       std::to_string(r.max_writer_wait) + " in a row)");
    check(r.over_k == 0u, tag + ": no prompt waits past the order's k (" + std::to_string(r.over_k) + " steps)");
    check(r.max_short_wait <= 1u, tag + ": a prompt with one piece left reads after at most one writing step (waited " +
                                      std::to_string(r.max_short_wait) + ")");
    check(r.piece_bucket_bad == 0u, tag + ": prompt rows alone get no writer bucket (" +
                                        std::to_string(r.piece_bucket_bad) + " steps)");
    check(r.idle_with_writers == 0u, tag + ": writers never wait on an empty step (" +
                                         std::to_string(r.idle_with_writers) + ")");
}

void test_counts() {
    const crw::Rule adaptive = on_rule();
    for (const uint32_t n : {1u, 2u, 4u, 8u, 12u, 16u, 24u}) {
        const Run on  = run(at_once(n), &adaptive);
        const Run off = run(at_once(n), nullptr);
        check_on(on, n, "adaptive");
        check(off.ok && off.done == n, at(n, "control") + ": every chat ends");
        if (n >= 2u) check(off.mixed > 0u, at(n, "control") + ": today's loop mixes (the test can fail)");
        if (n == 1u) check(on.plans == off.plans, at(n, "adaptive") + ": one chat plans every step as today");
    }
    check_on(run(at_once(25u), &adaptive), 25u, "adaptive, 24 slots");
}

// k forced: one writer from a short prompt and long prompts (7,000 tokens) beside it; never more writing steps than
// k while a prompt waits, and k reached.
void test_forced_k() {
    for (const uint32_t k : {1u, 2u, 3u, 4u}) {
        const crw::Rule r = on_rule(k);
        for (const uint32_t n : {2u, 8u, 16u}) {
            Scenario sn;
            sn.arrivals.push_back({0u, 1u, prompt_ids(1u, 300u), 400u});
            for (uint64_t id = 2u; id <= n; ++id) sn.arrivals.push_back({0u, id, prompt_ids(id, 7000u)});
            const Run         got = run(sn, &r);
            const std::string arm = "k " + std::to_string(k);
            check_on(got, n, arm);
            check(got.max_read_wait <= k, at(n, arm) + ": at most k writing steps (" + std::to_string(got.max_read_wait) + ")");
            check(got.max_read_wait == k, at(n, arm) + ": k writing steps reached (" + std::to_string(got.max_read_wait) + ")");
        }
    }
}

// The last 52 rows of a 2,100 token prompt, and a prefix hit leaving 100 rows (chat 1's 3,000 tokens, 2,900 shared)
// that arrives 2 writing steps into the k of a long prompt: each reads after at most one writing step.
void test_one_piece_left() {
    const crw::Rule adaptive = on_rule();
    Scenario        tail     = with_writers();
    tail.arrivals.push_back({30u, 7u, prompt_ids(7u, 2100u)});
    const Run t = run(tail, &adaptive);
    check_on(t, 5u, "last 52 rows");
    check(t.rows_read.at(7u) == 2100u, "last 52 rows: the prompt read whole");
    Scenario hit = with_writers();
    hit.trunc_room = 4096u;
    hit.arrivals.push_back({0u, 1u, prompt_ids(1u, 3000u), 4u});
    hit.arrivals.push_back({30u, 6u, prompt_ids(6u, 7000u), kMaxTokens, 20});
    std::vector<int32_t> shared = prompt_ids(1u, 2900u);
    for (int32_t i = 0; i < 100; ++i) shared.push_back(int32_t(210 + i % 40));
    hit.arrivals.push_back({32u, 101u, shared});
    const Run h = run(hit, &adaptive);
    check_on(h, 7u, "prefix hit, 100 rows left");
    check(h.rows_read.count(101u) == 1u && h.rows_read.at(101u) == 100u,
          "prefix hit: 2,900 rows from the cache, 100 read (got " +
              std::to_string(h.rows_read.count(101u) ? h.rows_read.at(101u) : 0u) + ")");
}

// Many short prompts in a row (500 tokens, one every 2 ticks) beside 4 writers: writers keep their bound.
void test_short_prompts_in_a_row() {
    const crw::Rule adaptive = on_rule();
    Scenario        sn       = with_writers();
    for (uint64_t i = 0u; i < 16u; ++i) sn.arrivals.push_back({10u + 2u * i, 20u + i, prompt_ids(20u + i, 500u)});
    check_on(run(sn, &adaptive), 20u, "short prompts in a row");
    check(run(sn, nullptr).mixed > 0u, "short prompts in a row, control: today's loop mixes");
}

// A stop, a cancel and a length end between a piece and its writing steps; a prompt blocked on pages.
void test_ends_and_blocks() {
    const crw::Rule k4 = on_rule(4u);
    Scenario        sn = with_writers();
    sn.arrivals.push_back({10u, 9u, prompt_ids(9u, 7000u)});
    sn.end = EndAfterPiece::kStopWriter;
    const Run stop = run(sn, &k4);
    check_on(stop, 5u, "stop after a piece");
    check(stop.fired && stop.stopped, "stop after a piece: a writer stopped between the piece and its writing steps");
    sn.end = EndAfterPiece::kCancelReader;
    const Run cancel = run(sn, &k4);
    check_on(cancel, 5u, "cancel after a piece");
    check(cancel.fired && cancel.cancelled, "cancel after a piece: the reading prompt cancelled");
    sn.end = EndAfterPiece::kNone;
    sn.arrivals.push_back({11u, 10u, prompt_ids(10u, 2500u), 2u});  // ends by length right after its first word
    check_on(run(sn, &k4), 6u, "length end after a piece");
    Scenario blocked = with_writers();
    blocked.arrivals.push_back({10u, 9u, prompt_ids(9u, 3000u)});
    blocked.tight_until = 40u;
    const crw::Rule adaptive = on_rule();
    const Run       b        = run(blocked, &adaptive);
    check_on(b, 5u, "prompt blocked on pages");
    check(b.rows_read.count(9u) == 1u && b.rows_read.at(9u) == 3000u, "blocked prompt: read once the pages free");
}

// A stopped chat (EOS, not yet freed) on a read step: no writer row, no writer bucket, as a prompt only step today.
void test_stopped_chat_read_step() {
    sc::SchedConfig cfg{};
    cfg.max_slots     = 4u;
    cfg.max_positions = 8192u;
    sc::BatchScheduler s(cfg);
    uint32_t a = 0u, b = 0u;
    s.admit(1u, 10u, 8u, 0u, -1, &a);
    s.commit_prefill(a, 10u);
    s.admit(2u, 10u, 8u, 0u, -1, &b);
    s.commit_prefill(b, 10u);
    (void)s.record_token(a, true);
    s.admit(3u, 3000u, 8u);
    const sc::StepPlan read = s.plan_step(2u, kPiece, crw::StepKind::kRead);
    check(read.decodes.empty() && read.prefills.size() == 1u && read.padded_decode_bucket == 0u &&
              read.next_lower_bucket == 0u,
          "stopped chat on a read step: no decode row and bucket 0 (got " + std::to_string(read.padded_decode_bucket) + ")");
}

// A read step with no piece: a long prompt arrives beside 4 writers, then a second scheduler holds every piece back
// for 40 ticks. The read step plans again as mixed: the writers write on every one of those ticks (no empty step), the
// order sees each step, and the prompt is read whole once the pieces come back.
void test_read_step_without_piece() {
    const crw::Rule adaptive = on_rule();
    Scenario        sn       = with_writers();
    sn.arrivals.push_back({10u, 9u, prompt_ids(9u, 7000u)});
    sn.hold_from  = 12u;
    sn.hold_until = 52u;
    const Run r   = run(sn, &adaptive);
    check(r.ok && r.done == 5u, "read step without a piece: every chat ends (" + std::to_string(r.done) + " ends)");
    check(r.idle_with_writers == 0u, "read step without a piece: writers never wait on an empty step (" +
                                         std::to_string(r.idle_with_writers) + ")");
    check(r.mixed == 0u, "read step without a piece: no step mixes (" + std::to_string(r.mixed) + ")");
    check(r.rows_read.count(9u) == 1u && r.rows_read.at(9u) == 7000u,
          "read step without a piece: the prompt read whole once the pieces come back");
}

// The order off (a hook with the rule off) plans every step exactly as no hook at all.
void test_off_equal() {
    for (const uint32_t n : {1u, 4u, 16u}) {
        const Run none = run(at_once(n), nullptr);
        const Run off  = run(at_once(n), nullptr, true);
        check(none.plans == off.plans && none.done == off.done, at(n, "off") + ": every step as with no hook");
    }
}

}  // namespace

int main() {
    setenv("BANZ_DSV41_PREFIX_REUSE", "1", 1);  // read once; only a card with truncate room reuses a prefix
    test_counts();
    test_forced_k();
    test_one_piece_left();
    test_short_prompts_in_a_row();
    test_ends_and_blocks();
    test_stopped_chat_read_step();
    test_read_step_without_piece();
    test_off_equal();
    std::printf("test_dsv41_rw_order: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
