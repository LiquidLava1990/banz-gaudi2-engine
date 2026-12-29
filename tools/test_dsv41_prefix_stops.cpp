// SPDX-License-Identifier: Apache-2.0
// test_dsv41_prefix_stops: BANZ_DSV41_PREFIX_STOPS (tools/banz_dsv41_serve.hpp) in the DeepSeek V4.1 request
// loop on a fake card, no card: chats with the same 34,581 token beginning read it once (a late chat gets one copy
// order at 32,768 with its window), one token different at 32,767 gives no copy at 32,768, a reset or cut donor gives
// no copy, the hold rules (only while shorter than reading, never after the reader is cancelled, a cancelled held chat
// leaves nothing), a failed rank ends the loop before the copied slot is ever stepped, the switch off changes nothing;
// the stop distance from the model's own ratios (the ratio-1 kv source has no compressor tails) and the row runs the
// ranks copy. The tails at a stop against a cold read run in the simulator (kernels/tests/stop_tails).
// usage: test_dsv41_prefix_stops <repo root>

#include "banz_dsv41_serve.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz/dsv41_views.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace sv = banz::dsv41::serve;
namespace ps = banz::dsv41::prefix_stops;
namespace dw = banz::dsv41;

constexpr size_t   kVocab = 200000u;
constexpr uint32_t kBegin = 34581u, kWindow = 128u, kChunk = 2048u, kRing = kWindow + kChunk, kRanks = 4u;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_fails;
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
}

// `kBegin` tokens every such prompt begins with (one different at `diverge`), then 8 of chat `own`.
std::vector<int32_t> prompt(int32_t own, uint32_t begin = kBegin, uint32_t diverge = UINT32_MAX) {
    std::vector<int32_t> ids(begin + 8u);
    for (uint32_t i = 0u; i < ids.size(); ++i) ids[i] = int32_t(i % 9973u) + 10 + (i >= begin ? own * 7 : 0);
    if (diverge < begin) ids[diverge] += 50000;
    return ids;
}

// A prompt of `len` tokens of its own, different from every shared beginning at row 0.
std::vector<int32_t> own_prompt(int32_t own, uint32_t len) {
    std::vector<int32_t> ids(len);
    for (uint32_t i = 0u; i < len; ++i) ids[i] = int32_t(i % 9973u) + 13 + own * 7;
    return ids;
}

std::string enqueue(uint64_t id, const std::vector<int32_t>& ids, const std::string& extra = "") {
    std::string s;
    for (const int32_t t : ids) s += (s.empty() ? "" : ",") + std::to_string(t);
    return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + s +
           "],\"max_tokens\":2,\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0,\"min_p\":0.0,\"stop\":[]," +
           "\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}" + extra + "}";
}

// The card as the stops see it: each slot's rows (the token every position was fed with, -1 unknown: compressed rows,
// index keys) and its window ring (the position each ring row holds). A save reads the ring; a copy moves the rows
// below the stop and puts the window back from the snapshot of each of four ranks.
class FakeCard final : public sv::BatchStepper {
public:
    struct Copy {
        uint32_t donor = 0u, target = 0u, depth = 0u;
        uint64_t window_bytes = 0u;
    };
    std::vector<Copy>                   copies;
    std::vector<uint32_t>               saves;
    std::vector<std::vector<int32_t>>   rows;
    std::vector<std::pair<uint32_t, int32_t>> stepped;  // slot and position of every step row
    uint32_t stale_saves = 0u, bad_windows = 0u, gaps = 0u;
    uint32_t step_ms     = 0u;  // how long each step takes, as a card's prefill chunk does
    bool     fail_copy = false;
    banz::core::PromptLadder ladder{};  // what prompt_ladder() gives (empty: none)
    uint32_t                 piece = 0u;  // prompt_piece_rows()

    explicit FakeCard(uint32_t slots) : rows(slots), ring_(slots, std::vector<int32_t>(kRing, -1)) {}

    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
    uint32_t max_prefix_truncate_room() const override { return kRing - kWindow; }
    banz::core::PromptLadder prompt_ladder() const override { return ladder; }
    uint32_t                 prompt_piece_rows() const override { return piece; }
    bool     reset_slot(uint32_t slot, std::string&) override {
        rows[slot].clear();
        std::fill(ring_[slot].begin(), ring_[slot].end(), -1);
        return true;
    }
    bool resume_slot(uint32_t slot, std::span<const int32_t>, uint64_t committed, bool, std::string&) override {
        if (rows[slot].size() < committed) ++gaps;
        rows[slot].resize(committed);
        return true;
    }
    bool step_batch(const std::vector<sv::BatchRow>& in, uint32_t, bool, std::vector<std::vector<float>>& logits,
                    std::string&) override {
        logits.assign(in.size(), {});
        if (step_ms > 0u) std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
        for (size_t i = 0u; i < in.size(); ++i) feed(in[i], logits[i]);
        return true;
    }
    bool prefix_stop(ps::Order& o, std::string& err) override {
        return o.kind == ps::Order::Kind::Save ? save(o) : copy(o, err);
    }

private:
    void feed(const sv::BatchRow& r, std::vector<float>& logits) {
        std::vector<int32_t>& s = rows[r.slot_id];
        if (size_t(r.position) != s.size()) ++gaps;  // a row must follow the slot's known rows
        s.resize(size_t(r.position));
        s.push_back(r.token);
        ring_[r.slot_id][size_t(r.position) % kRing] = r.position;
        stepped.push_back({r.slot_id, r.position});
        if (!r.want_logits) return;
        logits.assign(kVocab, 0.0f);
        logits[size_t(r.token + 1) % kVocab] = 10.0f;
    }
    std::vector<uint8_t> window_of(uint32_t slot, uint32_t depth) {
        std::vector<int32_t> w;
        for (uint32_t q = depth - kWindow; q < depth; ++q) {
            stale_saves += ring_[slot][q % kRing] != int32_t(q) ? 1u : 0u;
            w.push_back(rows[slot][q]);
        }
        return std::vector<uint8_t>(reinterpret_cast<uint8_t*>(w.data()), reinterpret_cast<uint8_t*>(w.data() + w.size()));
    }
    bool save(ps::Order& o) {
        saves.push_back(o.depth);
        o.window->ranks.assign(kRanks, window_of(o.donor, o.depth));
        return true;
    }
    bool copy(ps::Order& o, std::string& err) {
        if (fail_copy) return (err = "rank 2: the D2D copy of the compressed rows timed out", false);
        const std::vector<uint8_t> want = window_of(o.donor, o.depth);
        for (const auto& r : o.window->ranks) bad_windows += r != want ? 1u : 0u;
        rows[o.target].assign(rows[o.donor].begin(), rows[o.donor].begin() + o.depth);
        for (uint32_t q = o.depth - kWindow; q < o.depth; ++q) ring_[o.target][q % kRing] = int32_t(q);
        copies.push_back({o.donor, o.target, o.depth, o.window->bytes()});
        return true;
    }

    std::vector<std::vector<int32_t>> ring_;
};

banz::dsv41::sched::SchedConfig sched_cfg(uint32_t slots) {
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots                 = slots;
    cfg.max_positions             = 40000u;
    cfg.solo_prefill_budget       = kChunk;
    cfg.concurrent_prefill_budget = kChunk;
    cfg.max_slot_prefill_chunk    = kChunk;
    return cfg;
}

ps::Setup release_setup() {
    ps::Setup s;
    s.ratios = {0u, 0u, 2u, 2u, 1u, 1u};
    s.ring   = kRing;
    s.window = kWindow;
    s.rows_per_ms = ps::kRowsPerMs;
    return s;
}

// One loop over a fake card, the stops on when `stops` is set.
struct Rig {
    using Clock = std::chrono::steady_clock;
    std::vector<std::string> frames;
    std::vector<double>      at_ms;  // each frame's time from the rig's start
    Clock::time_point        start = Clock::now();
    sv::Wire                 wire{[this](const std::string& l) {
        frames.push_back(l);
        at_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    }};
    sv::Inbox                inbox{wire, true, false};
    FakeCard                 card;
    sv::BatchLoop            loop;
    Rig(uint32_t slots, ps::Stops* stops) : card(slots), loop(card, wire, inbox, kVocab, sched_cfg(slots)) {
        loop.set_prefix_stops(stops);
    }
    bool run(int max_ticks = 400) {
        for (int i = 0; i < max_ticks; ++i) {
            if (!loop.tick()) return false;
            if (loop.scheduler().empty() && loop.pending_count() == 0u) return true;
        }
        return true;
    }
    size_t count(const std::string& a, const std::string& b = "") const {
        return size_t(std::count_if(frames.begin(), frames.end(), [&](const std::string& f) {
            return f.find(a) != std::string::npos && (b.empty() || f.find(b) != std::string::npos);
        }));
    }
    // Rows the card stepped for slot `slot` at positions at or past `from`.
    size_t stepped_from(uint32_t slot, int32_t from) const {
        return size_t(std::count_if(card.stepped.begin(), card.stepped.end(),
                                    [&](const auto& s) { return s.first == slot && s.second >= from; }));
    }
};

// The stop distance is checked against the model's own ratios; a kv source of ratio 1 has no compressor and no tails
// (model.py: a plain projection), every one above 1 its pool; the settings that keep the stops off say why.
void test_ratio_rule(const std::string& repo) {
    ge::ModelGraphSpec spec;
    std::string        err;
    const std::string  path = repo + "/models/deepseek_v4_1_flash_1214.json";
    check(ge::ModelGraphSpec::load_file(path, spec, &err), "the 1214 spec loads: " + err);
    const std::vector<uint32_t>& ratios = spec.layer_schedule.compress_ratios;
    check(ps::distance_refusal(4096u, ratios).empty(), "every compress ratio of the 1214 divides the stop distance 4,096");
    std::vector<uint32_t> more = ratios;
    more.push_back(3u);
    check(ps::distance_refusal(4096u, more).find("ratio 3") != std::string::npos,
          "a ratio of 3 leaves an open group at 4,096 and is refused by name");
    dw::RankDriver     d;
    dw::DriverOptions  o;
    o.spec_path = path;
    o.layers    = spec.layer_schedule.kv_source_layers;
    check(d.compile(o, &err), "the kv source layers compile: " + err);
    const std::vector<dw::CompressorTailsVa> pools = dw::compressor_layers(d.graph());
    for (const uint32_t layer : spec.layer_schedule.kv_source_layers) {
        const bool pooled = std::any_of(pools.begin(), pools.end(), [&](const auto& t) { return t.layer == int32_t(layer); });
        check(pooled == (spec.compress_ratio(layer) > 1u),
              "kv source " + std::to_string(layer) + " of ratio " + std::to_string(spec.compress_ratio(layer)) +
                  (pooled ? " has its compressor tails" : " has no compressor tails"));
    }
    const ps::Setup s = release_setup();
    ps::Gates       g;
    check(ps::setup_refusal(s, g).empty(), "the release settings take the stops");
    g.shared_pages = true;
    check(ps::setup_refusal(s, g).find("BANZ_UNIFIED_KV_POOL") != std::string::npos, "shared pages: refused by name");
    g.shared_pages = false;
    g.batch_step   = false;
    check(ps::setup_refusal(s, g).find("BANZ_DSV41_BATCH_STEP") != std::string::npos, "the serial adapter: refused by name");
}

// The rows the ranks move: the window's ring rows (one run, two where the ring wraps), the compressed rows of a write
// table (neighbouring blocks merged, a hole or a short table refused), and when the window is still in the ring.
void test_runs() {
    using R = std::vector<ps::Run>;
    check(ps::ring_runs(32768u, kWindow, kRing) == R{{(32768u - kWindow) % kRing, kWindow}}, "window at 32,768: one run");
    check(ps::ring_runs(2200u, kWindow, kRing) == R{{2072u, 104u}, {0u, 24u}}, "a window across the ring's end: two runs");
    const std::vector<int32_t> table{5, 6, 9};
    check(ps::table_runs(table, 64u, 150u) == R{{320u, 128u}, {576u, 22u}}, "blocks 5 and 6 merge, block 9 holds 22 rows");
    check(ps::table_runs(std::vector<int32_t>{5, -1}, 64u, 100u).empty(), "a table with a hole gives no run");
    check(ps::table_runs(table, 64u, 200u).empty(), "a table shorter than the rows gives no run");
    check(ps::window_in_ring(4096u, 2048u, 4096u, kRing, kWindow), "a step that ends at the stop keeps its window");
    check(ps::window_in_ring(4096u, 4000u, 6000u, kRing, kWindow), "a chunk of 2,000 across the stop keeps it");
    check(!ps::window_in_ring(4096u, 4000u, 6200u, kRing, kWindow), "2,104 rows past the stop overwrite it");
    check(ps::window_in_ring(4096u, 2048u, 4096u, kWindow, kWindow) &&
              !ps::window_in_ring(4096u, 2048u, 4100u, kWindow, kWindow),
          "a ring of 128 rows (combined read) keeps the window only when the step ends at the stop");
}

// The core rule on the loop's read line (shortest read first, pieces of 2,048, the release speed): a late chat waits
// while its stop, counted with the line ahead of the reader, is not later than reading itself in that line; short
// chats read ahead of the reader do not send it away (the DeepSeek case of the line model: under the old rule,
// counted on its wait so far, all seven late chats went at 11 to 16 s and read 18,197 rows each); a reader that leaves
// lets it go and it never waits again; a chat let through before it is seated stands on the board for the next one
// of its beginning; a line that stopped moving lets waiters go; a chat that leaves the queue leaves nothing.
void test_holds() {
    ps::Stops stops(release_setup());
    const std::vector<int32_t> late = prompt(2);
    stops.seat(0u, 1u, prompt(1), 0u);
    check(stops.waits(2u, late), "a late chat waits for the reader's stop at 32,768");
    stops.seat(1u, 5u, own_prompt(50, 2000u), 0u);
    stops.seat(2u, 6u, own_prompt(60, 8000u), 0u);
    check(stops.waits(2u, late), "two short chats read ahead of the reader: the late chat still waits");
    stops.gone(0u);  // the reader cancelled (or failed)
    check(!stops.waits(2u, late), "its reader cancelled: the late chat reads itself");
    stops.seat(3u, 3u, prompt(1), 0u);
    check(!stops.waits(2u, late), "once it reads itself it never waits again, even for a new reader");
    stops.forget(2u);
    stops.forget(9u);  // never asked: nothing to do
    stops.gone(1u);
    stops.gone(2u);
    stops.gone(3u);
    check(stops.asked() == 0u && stops.held() == 0u, "chats that left the queue leave nothing behind");
    check(!stops.waits(7u, prompt(7)), "no reader: the first chat of a beginning reads");
    check(stops.waits(8u, prompt(8)), "asked in the same pass before the first is seated: the second waits for it");
    stops.forget(7u);
    stops.forget(8u);
    ps::Setup fast   = release_setup();
    fast.rows_per_ms = 1000.0;  // the stall window is 4 pieces: 8.2 ms
    ps::Stops stalled(fast);
    stalled.seat(0u, 1u, prompt(1), 0u);
    check(stalled.waits(2u, late), "a fast line: the late chat waits");
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    check(!stalled.waits(2u, late), "the reader did not move for the stall window: the late chat goes");
}

// A stop of slot 0 cut below its depth or reset dies; one at or below the cut lives on; tokens compared whole.
void test_cut_donor() {
    ps::Stops                  stops(release_setup());
    const std::vector<int32_t> ids = prompt(1);
    for (const uint32_t depth : {16384u, 32768u}) stops.keep(stops.make(0u, depth, ids));
    const std::vector<int32_t> late = prompt(2);
    check(stops.find(late, late.size() - 1u) != nullptr && stops.find(late, late.size() - 1u)->seq_len == 32768u,
          "the deepest stop inside the late chat's beginning is found");
    const std::vector<int32_t> off = prompt(2, kBegin, 32767u);
    check(stops.find(off, off.size() - 1u)->seq_len == 16384u, "one token different at 32,767: 32,768 is not found");
    stops.cut(0u, 20000u);
    check(stops.size() == 1u && stops.find(late, late.size() - 1u)->seq_len == 16384u,
          "the donor cut to 20,000: stop 32,768 dies, 16,384 lives");
    stops.seat(0u, 7u, ids, 16384u);  // a chat restored on the donor at 16,384 keeps the rows below
    check(stops.size() == 1u, "a stop at a restore on the same slot lives on");
    stops.cut(0u, 0u);
    check(stops.size() == 0u && stops.find(late, late.size() - 1u) == nullptr, "the donor reset: no stop is left");
    check(stops.line().find("lost with their slot 2") != std::string::npos, "both counted lost: " + stops.line());
}

// The slots a set of copies landed on.
std::set<uint32_t> targets(const std::vector<FakeCard::Copy>& copies) {
    std::set<uint32_t> t;
    for (const auto& c : copies) t.insert(c.target);
    return t;
}

// Eight chats with the same 34,581 token beginning arrive together: one reads, the seven others wait and then each
// gets one copy order at 32,768 with the window of all four ranks, and reads only its own rows past it.
void test_eight_chats_one_reader() {
    ps::Stops stops(release_setup());
    Rig       rig(8u, &stops);
    for (uint64_t id = 1u; id <= 8u; ++id) rig.inbox.line(enqueue(id, prompt(int32_t(id))));
    check(rig.run(), "eight chats: the loop runs");
    check(rig.count("\"event\":\"done\"") == 8u, "eight chats: every chat ends");
    const auto& c        = rig.card.copies;
    const bool  at_stop  = std::all_of(c.begin(), c.end(), [&](const auto& x) {
        return x.depth == 32768u && x.donor == c.front().donor && x.window_bytes == uint64_t(kRanks) * kWindow * 4u;
    });
    check(c.size() == 7u && at_stop && targets(c).size() == 7u,
          "seven late chats: one copy order each at 32,768 from the reader, the window of four ranks");
    size_t below = 0u;
    for (const uint32_t t : targets(c)) below += rig.stepped_from(t, 0) - rig.stepped_from(t, 32768);
    check(below == 0u, "no late chat reads a row below the stop: " + std::to_string(below) + " rows");
    bool same = true;
    for (const uint32_t t : targets(c)) same = same && std::equal(rig.card.rows[t].begin(), rig.card.rows[t].begin() + kBegin,
                                                                  prompt(0).begin());
    check(same, "every copied slot holds the shared beginning, row for row");
    check(rig.card.stale_saves == 0u && rig.card.bad_windows == 0u && rig.card.gaps == 0u,
          "no stale window saved, every rank's window put back, no row out of order");
    check(stops.asked() == 0u && stops.held() == 0u, "nothing kept for the chats that waited");
}

// Eight chats of one beginning queued before the loop's first pass: the pass asks them in turn, and the first is
// seated (a reader on the board) before the second is asked, so after that one pass one chat reads and seven wait;
// in the end exactly one slot read the beginning from row 0.
void test_one_pass() {
    ps::Stops stops(release_setup());
    Rig       rig(8u, &stops);
    for (uint64_t id = 1u; id <= 8u; ++id) rig.inbox.line(enqueue(id, prompt(int32_t(id))));
    check(rig.loop.tick(), "one pass: the first tick");
    check(rig.loop.pending_count() == 7u && stops.held() == 7u,
          "one pass of 8 chats: one seated, seven held (" + std::to_string(rig.loop.pending_count()) + " pending)");
    check(rig.run(), "one pass: the loop runs");
    std::set<uint32_t> from_zero;
    for (const auto& [slot, pos] : rig.card.stepped) {
        if (pos == 0) from_zero.insert(slot);
    }
    check(from_zero.size() == 1u && rig.card.copies.size() == 7u,
          "one pass: exactly one slot read the beginning, seven copies (" + std::to_string(from_zero.size()) + " reads)");
}

// One token different at 32,767: the stop at 32,768 is not inside the late chat's beginning, so it gets no copy there
// (the one at 16,384 is inside, and is the one it gets).
void test_one_token_different() {
    ps::Stops stops(release_setup());
    Rig       rig(2u, &stops);
    rig.inbox.line(enqueue(1u, prompt(1)));
    rig.inbox.line(enqueue(2u, prompt(2, kBegin, 32767u)));
    check(rig.run(), "one token different: the loop runs");
    const auto& c = rig.card.copies;
    check(c.size() == 1u && c.front().depth == 16384u, "one token different at 32,767: no copy at 32,768, one at 16,384");
}

// The donor slot reset by a new chat: the stops of its rows die and a late chat reads itself.
void test_reset_donor() {
    ps::Stops stops(release_setup());
    Rig       rig(2u, &stops);
    rig.inbox.line(enqueue(1u, prompt(1)));
    check(rig.run(), "reset donor: the reader runs");
    check(rig.card.saves.size() == 2u, "the reader saved two stops");
    rig.inbox.line(enqueue(2u, prompt(2, 300u), ",\"slot_affinity\":0"));
    check(rig.run(), "reset donor: a new chat takes the donor's slot");
    rig.inbox.line(enqueue(3u, prompt(3)));
    check(rig.run(), "reset donor: the late chat runs");
    check(rig.card.copies.empty() && stops.line().find("lost with their slot 2") != std::string::npos,
          "a reset donor gives no copy, its two stops counted lost: " + stops.line());
}

// The reader cancelled while a late chat waits: the late chat reads itself at once and never waits again.
void test_reader_cancelled() {
    ps::Stops stops(release_setup());
    Rig       rig(2u, &stops);
    rig.inbox.line(enqueue(1u, prompt(1)));
    rig.inbox.line(enqueue(2u, prompt(2)));
    for (int i = 0; i < 3; ++i) check(rig.loop.tick(), "reader cancelled: tick");
    check(rig.loop.pending_count() == 1u && stops.held() == 1u, "the late chat is held while the reader reads");
    rig.inbox.line("{\"cmd\":\"cancel\",\"id\":1}");
    check(rig.run(), "reader cancelled: the loop runs");
    check(rig.card.copies.empty() && rig.count("\"event\":\"done\"") == 1u && stops.held() == 0u,
          "the reader cancelled: the late chat read itself and ended");
}

// A held chat cancelled in the queue leaves nothing behind; the reader goes on.
void test_held_cancelled() {
    ps::Stops stops(release_setup());
    Rig       rig(2u, &stops);
    rig.inbox.line(enqueue(1u, prompt(1)));
    rig.inbox.line(enqueue(2u, prompt(2)));
    for (int i = 0; i < 3; ++i) check(rig.loop.tick(), "held cancelled: tick");
    rig.inbox.line("{\"cmd\":\"cancel\",\"id\":2}");
    check(rig.loop.tick(), "held cancelled: the cancel is taken");
    check(rig.loop.pending_count() == 0u && stops.asked() == 0u, "a held chat cancelled in the queue leaves nothing");
    check(rig.run() && rig.count("\"event\":\"done\"") == 1u && rig.card.copies.empty(), "the reader ends alone");
}

// A rank fails the copy: the loop ends as a failed step does, the waiting chat and the reader are told, and no row of
// the half copied slot is ever stepped.
void test_failed_rank() {
    ps::Stops stops(release_setup());
    Rig       rig(2u, &stops);
    rig.card.fail_copy = true;
    rig.inbox.line(enqueue(1u, prompt(1)));
    rig.inbox.line(enqueue(2u, prompt(2)));
    check(!rig.run(), "a failed rank ends the loop");
    const uint32_t reader = rig.card.stepped.front().first;
    check(rig.stepped_from(reader, 0) == rig.card.stepped.size(), "no row of the half copied slot is stepped");
    check(rig.count("\"event\":\"error\"", "rank 2") == 2u, "both chats get the rank's error");
}

// The switch off: no stop order, every chat reads its whole prompt, nothing is held.
void test_switch_off() {
    check(!ps::on(nullptr) && !ps::on("0") && ps::on("1"), "BANZ_DSV41_PREFIX_STOPS is on only at 1");
    Rig rig(2u, nullptr);
    rig.inbox.line(enqueue(1u, prompt(1)));
    rig.inbox.line(enqueue(2u, prompt(2)));
    check(rig.run(), "switch off: the loop runs");
    check(rig.card.copies.empty() && rig.card.saves.empty() && rig.count("\"event\":\"done\"") == 2u,
          "switch off: no stop order, both chats end");
    check(rig.stepped_from(0u, 0) >= kBegin + 8u && rig.stepped_from(1u, 0) >= kBegin + 8u,
          "switch off: both chats read their whole prompt");
}

// The ready line the runner sends: with the stops off it is byte for byte today's (no queue room), with them on it
// names all the room (core kQueueRoomAll: the server sends up to max_inflight, so a waiting chat is never refused).
void test_ready_room() {
    check(sv::ready_frame(4u, 8u, true, false) == sv::format_ready(4u, 8u, true),
          "stops off: the ready line is byte for byte today's");
    const std::string all = ",\"queue_room\":" + std::to_string(banz::core::stops::kQueueRoomAll);
    check(sv::ready_frame(4u, 8u, true, true).find(all) != std::string::npos,
          "stops on: the ready line names all the room (" + all.substr(1) + ") beside 8 places");
    check(sv::ready_frame(4u, 1u, false, true) == sv::format_ready(4u, 1u, false), "one place: no queue room");
}

// The times of chat `id`'s queued heartbeats and, last, of its first other frame (it left the queue); -1 if none.
std::vector<double> beats_of(const Rig& rig, uint64_t id) {
    const std::string   me = "\"id\":" + std::to_string(id) + ",";
    std::vector<double> out;
    for (size_t i = 0u; i < rig.frames.size(); ++i) {
        if (rig.frames[i].find(me) == std::string::npos) continue;
        out.push_back(rig.at_ms[i]);
        if (rig.frames[i].find("\"queued\":true") == std::string::npos) return out;
    }
    out.push_back(-1.0);
    return out;
}

// Chats held for a stop in the runner queue each get a queued heartbeat at most kBeatMs apart until they leave it,
// from the start: the server counts a chat as still queued for 1.5 s after a beat, and only such a chat is held to its
// wait limit (stops-wait 325b008), so a held chat beaten every 2 s has no wait limit and its client no sign of life.
void test_held_beats() {
    constexpr double kBeatMs = 700.0;  // the 500 ms beat plus one 100 ms step and slack
    ps::Stops        stops(release_setup());
    Rig              rig(8u, &stops);
    rig.card.step_ms = 100u;
    for (uint64_t id = 1u; id <= 8u; ++id) rig.inbox.line(enqueue(id, prompt(int32_t(id))));
    check(rig.run(), "held beats: the loop runs");
    size_t waited = 0u, late = 0u;
    for (uint64_t id = 1u; id <= 8u; ++id) {
        const std::vector<double> t = beats_of(rig, id);  // the beats, then the time it left the queue
        double gap = t.back() < 0.0 ? 1e9 : t.front();
        for (size_t i = 1u; i < t.size(); ++i) gap = std::max(gap, t[i] - t[i - 1u]);
        waited += t.back() > kBeatMs ? 1u : 0u;  // the reader leaves with its first piece
        late += gap > kBeatMs ? 1u : 0u;
    }
    check(waited == 7u && late == 0u, "seven chats wait for the stop (" + std::to_string(waited) + "), each beaten at "
                                      "most 700 ms apart until it leaves the queue (" + std::to_string(late) +
                                      " beaten later)");
}

// The rule's clock in the counted cases: the fake card's steps, 5 ms each (Stops::set_clock), so host load moves nothing.
double g_step_clock_ms = 0.0;
double step_clock() { return g_step_clock_ms; }

// Seven chats held for one reader's stop while a stream of late unrelated chats of `late_len` tokens arrives, one each
// step for 200 steps, the line weighed at the fake card's speed (one 2,048 row piece a 5 ms step). The late chats pass
// the held ones on free places only until a held chat's wait ends: at the latest at its bound (core wait_bound_ms: 2
// times its own read alone plus the stall window, fixed at its first ask), after which it is first by arrival for the
// next free place and no late chat goes in before it. Counted (`wall` false): the rule runs on the step clock, every
// time below is steps x 5 ms, and the card does not sleep; `wall`: the steady clock and a card that sleeps 5 ms a
// step, the timing case that runs alone (test_dsv41_prefix_stops_timing).
void stream_case(uint32_t late_len, bool wall) {
    constexpr int    kSteps = 200;
    constexpr double kStepMs = 5.0;
    const double     slack  = wall ? 50.0 : 2.0 * kStepMs;  // its first ask comes in the first step, a place is seen free once a step
    ps::Setup        s      = release_setup();
    s.rows_per_ms           = double(kChunk) / kStepMs;
    const double alone      = 2.0 * double(kBegin + 8u) / s.rows_per_ms;  // its rows and the reader's, both whole
    const double bound      = banz::core::stops::wait_bound_ms(alone, ps::line_of(s));
    ps::Stops    stops(s);
    g_step_clock_ms = 0.0;
    if (!wall) stops.set_clock(&step_clock);
    Rig rig(8u, &stops);
    rig.card.step_ms = wall ? uint32_t(kStepMs) : 0u;
    for (uint64_t id = 1u; id <= 8u; ++id) rig.inbox.line(enqueue(id, prompt(int32_t(id))));
    std::map<uint64_t, double> in_ms;  // the time each chat was first seen seated
    for (int step = 0; step < kSteps && rig.loop.tick(); ++step) {
        g_step_clock_ms += kStepMs;
        rig.inbox.line(enqueue(100u + uint64_t(step), own_prompt(100 + step, late_len)));
        const double now = wall ? std::chrono::duration<double, std::milli>(Rig::Clock::now() - rig.start).count()
                                : g_step_clock_ms;
        for (uint64_t id = 1u; id <= 100u + uint64_t(step); id = id == 8u ? 100u : id + 1u) {
            if (!in_ms.count(id) && rig.loop.scheduler().find_slot(id)) in_ms[id] = now;
        }
    }
    double last_held = 0.0;
    for (uint64_t id = 2u; id <= 8u; ++id) last_held = in_ms.count(id) ? std::max(last_held, in_ms[id]) : 1e18;
    size_t passed = 0u;
    for (const auto& [id, t] : in_ms) passed += id >= 100u && t > bound + slack && t < last_held ? 1u : 0u;
    const std::string what = std::string(wall ? "wall clock " : "counted ") + "stream of " + std::to_string(late_len) +
                             " token chats: the seven held chats in by " + std::to_string(int(last_held)) + " ms (bound " +
                             std::to_string(int(bound)) + " ms), " + std::to_string(passed) +
                             " late chats in past the bound before them";
    check(last_held < 1e17 && passed == 0u, what);
    check(rig.run(8000) && rig.count("\"event\":\"done\"") == size_t(8 + kSteps), "stream: every chat ends");
}

void test_held_against_a_stream() {
    stream_case(64u, false);
    stream_case(4096u, false);
    stream_case(30000u, false);
}

// What a copy order of `count` pieces queued and waited for when the submit of piece `fail_at` is refused.
struct Copied {
    bool                  ok = false;
    std::vector<uint64_t> waits;
    std::string           err;
};

Copied copy_with_refusal(size_t count, size_t fail_at) {
    Copied   out;
    uint64_t queued = 0u;
    out.ok          = ps::copy_batched(
        count,
        [&](size_t i, uint64_t& target, std::string& err) {
            if (i == fail_at) return (err = "submit refused", false);
            target = ++queued;
            return true;
        },
        [&](uint64_t target, std::string&) {
            out.waits.push_back(target);
            return true;
        },
        out.err);
    return out;
}

// A refused submit in a copy order: the copies queued since the last wait are waited for before the order fails, so
// none runs on into a slot the loop hands out again; with nothing queued since the last wait there is no extra wait.
void test_copy_refused() {
    const Copied mid = copy_with_refusal(40u, 34u);
    check(!mid.ok && mid.err == "submit refused" && mid.waits == std::vector<uint64_t>{32u, 34u},
          "refused at piece 34: the order fails after waiting for pieces 32 and 33");
    check(copy_with_refusal(40u, 32u).waits == std::vector<uint64_t>{32u}, "refused right after a wait: no extra wait");
    check(copy_with_refusal(40u, 0u).waits.empty(), "refused at the first piece: nothing to wait for");
    const Copied whole = copy_with_refusal(40u, 99u);
    check(whole.ok && whole.waits == std::vector<uint64_t>{32u, 40u}, "no refusal: a wait every 32 and at the end");
}

}  // namespace

// The ladder on (DeepSeek's: L 40, a 21, W 128, D 160; pieces of 2,048; the loop adds the truncate room 2,048 as its
// resume rows): two chats with the same 35,760 token beginning arrive together. The reader's ladder end would be 30,720
// and its floor 33,152, above its deepest stop 32,768 (inside the part that runs every layer); the end moves down to
// 28,672 so the stop is saved, and the late chat gets its copy at 32,768 as with the ladder off.
void test_ladder_keeps_a_stop() {
    for (const bool on : {false, true}) {
        ps::Stops stops(release_setup());
        Rig       rig(2u, &stops);
        if (on) rig.card.ladder = banz::core::PromptLadder{40u, 21u, 128u, 160u};
        rig.card.piece = kChunk;
        for (uint64_t id = 1u; id <= 2u; ++id) rig.inbox.line(enqueue(id, prompt(int32_t(id), 35760u)));
        const std::string arm = on ? "ladder on" : "ladder off";
        check(rig.run() && rig.count("\"event\":\"done\"") == 2u, arm + ": both chats end");
        const auto& c = rig.card.copies;
        check(c.size() == 1u && c.front().depth == 32768u,
              arm + ": the late chat gets one copy at 32,768 (" + std::to_string(c.size()) + " copies)");
        check(rig.card.stale_saves == 0u && rig.card.gaps == 0u, arm + ": no stale window saved, no row out of order");
    }
}

int main(int argc, char** argv) {
    const std::string repo = argc > 1 ? argv[1] : ".";
    ::setenv("BANZ_PROMPT_LADDER", "1", 1);  // read once; only a card that gives a ladder runs one
    if (argc > 2 && std::string(argv[2]) == "--timing") {  // the wall clock case, run alone (RUN_SERIAL)
        stream_case(4096u, true);
        std::printf("%s: %d checks, %d failed\n", g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
        return g_fails == 0 ? 0 : 1;
    }
    test_ratio_rule(repo);
    test_runs();
    test_holds();
    test_cut_donor();
    test_eight_chats_one_reader();
    test_one_pass();
    test_one_token_different();
    test_reset_donor();
    test_reader_cancelled();
    test_held_cancelled();
    test_failed_rank();
    test_switch_off();
    test_ready_room();
    test_copy_refused();
    test_held_beats();
    test_held_against_a_stream();
    test_ladder_keeps_a_stop();
    std::printf("%s: %d checks, %d failed\n", g_fails == 0 ? "PASS" : "FAIL", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
