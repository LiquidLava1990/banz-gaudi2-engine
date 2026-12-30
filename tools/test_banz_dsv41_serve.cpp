// SPDX-License-Identifier: Apache-2.0
// test_banz_dsv41_serve: the 1214 runner's request loop (tools/banz_dsv41_serve.hpp, e2 HANDOFF C3e9a) on a fake
// stepper, no card: the frames of a greedy request, EOS, the position bound, a refused prompt, a cancel, a failed
// step, the thinking flag, seeded sampling, pings, a bad line, shutdown, and the 1214 server's effort names.

#include "banz_dsv41_serve.hpp"
#include "banz/core/serve/kv_mirror.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace sv = banz::dsv41::serve;
namespace ck = banz::core::serve::kv_mirror;
namespace p3 = ::banz::core::stdio;

constexpr size_t kVocab = 200000u;

int g_checks = 0;
int g_fails  = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::printf("FAIL %s\n", what.c_str());
    }
}

bool has(const std::string& frame, const std::string& part) { return frame.find(part) != std::string::npos; }

// Each step's logits peak at next(token); positions and resets are recorded; a step at `fail_at` fails.
class Fake final : public sv::Stepper {
public:
    std::function<int32_t(int32_t)> next = [](int32_t t) { return t + 1; };
    std::vector<int32_t>            positions;
    int                             resets  = 0;
    int32_t                         fail_at = -1;

    bool reset(std::string&) override {
        ++resets;
        positions.clear();
        return true;
    }
    uint64_t free_hbm_bytes() const override { return 64ull << 30; }
    bool step(int32_t p, int32_t token, bool want, std::vector<float>& logits, std::string& err) override {
        positions.push_back(p);
        if (p == fail_at) return (err = "fake failure", false);
        if (want) {
            logits.assign(kVocab, 0.0f);
            logits[size_t(next(token)) % kVocab] = 10.0f;
        }
        return true;
    }
};

struct Rig {
    std::vector<std::string> frames;
    sv::Wire                 wire{[this](const std::string& l) { frames.push_back(l); }};
    sv::Inbox                inbox{wire};
    Fake                     fake;
    sv::Loop                 loop{fake, wire, inbox, kVocab};
};

std::string generate(uint64_t id, const std::vector<int32_t>& prompt, uint32_t max_tokens, const std::string& extra = "") {
    std::string ids;
    for (const int32_t t : prompt) ids += (ids.empty() ? "" : ",") + std::to_string(t);
    return "{\"cmd\":\"generate\",\"id\":" + std::to_string(id) + ",\"prompt_ids\":[" + ids +
           "],\"max_tokens\":" + std::to_string(max_tokens) + ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0" +
           ",\"min_p\":0.0,\"stop\":[],\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}" + extra + "}";
}

std::vector<int32_t> run_of(int32_t first, size_t n) {
    std::vector<int32_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = first + int32_t(i);
    return v;
}

void test_greedy_length() {
    Rig rig;
    rig.inbox.line(generate(7, {5, 6, 7}, 3, ",\"reasoning_effort\":\"low\""));
    p3::StdioGenerateReq req;
    const bool           queued = rig.frames.empty() && rig.inbox.next(req); // a refused line queues nothing
    check(queued, "greedy: the 1214 server's effort name low parses (the runner ignores it)");
    if (!queued) return;
    check(rig.loop.serve(req), "greedy: serve ok");
    check(rig.fake.resets == 1, "greedy: one reset");
    check(rig.fake.positions == std::vector<int32_t>({0, 1, 2, 3, 4}), "greedy: positions 0 to 4");
    check(rig.frames.size() == 6u, "greedy: 3 progress, 2 token, 1 terminal frames");
    if (rig.frames.size() != 6u) return;
    check(has(rig.frames[0], "\"event\":\"progress\"") && has(rig.frames[0], "\"id\":7"), "greedy: progress frame");
    check(has(rig.frames[3], "\"tok\":8") && has(rig.frames[3], "\"done\":false"), "greedy: first token 8");
    check(has(rig.frames[4], "\"tok\":9"), "greedy: second token 9");
    check(has(rig.frames[5], "\"tok\":10") && has(rig.frames[5], "\"finish_reason\":\"length\"") &&
              has(rig.frames[5], "\"output_tokens\":3") && has(rig.frames[5], "\"prompt_tokens\":3"),
          "greedy: terminal carries token 10, length, 3 out, 3 in");
    check(has(rig.frames[5], "\"free_hbm_bytes\":68719476736") && has(rig.frames[5], "\"free_hbm_gib\":64.000"),
          "greedy: terminal stats report the ranks' free HBM (the server's admission reads it)");
}

void test_eos_and_cancel() {
    Rig rig;
    rig.fake.next = [](int32_t t) { return t == 20 ? sv::kEosId : t + 1; };
    rig.inbox.line(generate(3, {18}, 10));
    p3::StdioGenerateReq req;
    check(rig.inbox.next(req) && rig.loop.serve(req), "eos: serve ok");
    check(rig.frames.size() == 4u && has(rig.frames.back(), "\"finish_reason\":\"stop\"") &&
              !has(rig.frames.back(), "\"tok\"") && has(rig.frames.back(), "\"output_tokens\":3"),
          "eos: tokens 19 and 20 then a stop terminal without the EOS id");
    rig.frames.clear();
    rig.inbox.line("{\"cmd\":\"cancel\",\"id\":5}");
    rig.inbox.line(generate(5, {1, 2}, 4));
    check(rig.inbox.next(req) && rig.loop.serve(req), "cancel: serve ok");
    check(rig.frames.size() == 1u && has(rig.frames[0], "\"finish_reason\":\"cancelled\"") && rig.fake.positions.empty(),
          "cancel: a cancelled terminal before any step");
}

void test_bounds_and_failure() {
    Rig                  rig;
    p3::StdioGenerateReq req;
    rig.inbox.line(generate(1, run_of(2, 512), 4));
    check(rig.inbox.next(req) && rig.loop.serve(req), "long prompt: serve ok");
    check(rig.frames.size() == 1u && has(rig.frames[0], "below 512 tokens") && rig.fake.resets == 0,
          "long prompt: refused before any step");
    rig.frames.clear();
    rig.inbox.line(generate(2, run_of(2, 510), 100));
    check(rig.inbox.next(req) && rig.loop.serve(req), "bound: serve ok");
    check(!rig.frames.empty() && has(rig.frames.back(), "\"finish_reason\":\"length\"") &&
              has(rig.frames.back(), "\"output_tokens\":3") && rig.fake.positions.back() == 511,
          "bound: 3 tokens, the last step at position 511");
    rig.frames.clear();
    rig.fake.fail_at = 1;
    rig.inbox.line(generate(4, {9, 9, 9}, 2));
    check(rig.inbox.next(req) && !rig.loop.serve(req), "failure: serve reports the failed step");
    check(!rig.frames.empty() && has(rig.frames.back(), "fake failure") && has(rig.frames.back(), "\"id\":4"),
          "failure: an error frame for the request");
}

void test_thinking_and_sampling() {
    Rig rig;
    rig.fake.next = [](int32_t t) { return t == sv::kThinkClose ? 42 : t + 1; };
    p3::StdioGenerateReq req;
    rig.inbox.line(generate(6, {3, sv::kThinkOpen}, 3));
    check(rig.inbox.next(req) && rig.loop.serve(req), "thinking: serve ok");
    check(rig.frames.size() == 5u, "thinking: 2 progress, 2 token, 1 terminal frames");
    if (rig.frames.size() == 5u) {
        check(has(rig.frames[2], "\"tok\":128822") && has(rig.frames[2], "\"is_thinking\":true"), "thinking: the close tag is thinking");
        check(has(rig.frames[3], "\"tok\":42") && has(rig.frames[3], "\"is_thinking\":false"), "thinking: the answer is not");
    }
    std::vector<float> logits(kVocab, 0.0f);
    logits[77] = 30.0f;
    p3::SamplingParams sp;
    sp.temperature = 0.7f;
    sp.seed        = 3u;
    const sv::Pick a = sv::sample(logits, sp, 0u), b = sv::sample(logits, sp, 0u);
    check(a.token == 77 && b.token == 77 && a.prob > 0.99, "sampling: a peaked draw takes the peak, seeded");
    check(sv::greedy(logits).token == 77 && sv::sample({}, sp, 0u).token == -1, "sampling: greedy peak, empty refused");
}

void test_inbox() {
    Rig rig;
    rig.inbox.line("{\"cmd\":\"ping\",\"seq\":9}");
    check(rig.frames.size() == 1u && rig.frames[0] == p3::format_pong_jsonl(9u), "inbox: ping answered at once");
    rig.inbox.line("{not json");
    check(rig.frames.size() == 2u && has(rig.frames[1], "error"), "inbox: a bad line gets an error frame");
    rig.inbox.line("   ");
    check(rig.frames.size() == 2u, "inbox: a blank line is skipped");
    check(sv::without_effort("{\"reasoning_effort\": \"off\",\"levers\":{\"reasoning_effort\":\"low\"},\"x\":1}") ==
              "{\"reasoning_effort\": null,\"levers\":{\"reasoning_effort\":null},\"x\":1}",
          "effort: every effort name to null");
    check(sv::without_effort("{\"reasoning_effort\":null}") == "{\"reasoning_effort\":null}", "effort: null stays");
    rig.inbox.line("{\"cmd\":\"shutdown\"}");
    p3::StdioGenerateReq req;
    check(!rig.inbox.next(req), "inbox: shutdown closes it");
    check(sv::format_ready(4u) ==
              "{\"event\":\"ready\",\"model\":\"deepseek_v4.1_flash_1214\",\"tp\":4,\"protocol_version\":1,\"max_slots\":1}",
          "ready line: protocol v1, one slot");
    const std::string ready_off = sv::format_ready(4u, 8u, true, false);
    check(sv::format_ready(4u, 8u, true, false, 0u) == ready_off && ready_off.find("queue_room") == std::string::npos,
          "ready line: no queue room, today's bytes");
    check(has(sv::format_ready(4u, 8u, true, false, 7u), ",\"queue_room\":7"), "ready line: v2 names its queue room");
    check(sv::format_ready(4u, 1u, true, false, 7u).find("queue_room") == std::string::npos,
          "ready line: one slot, no queue room");
    check(has(ready_off, "\"prefix_checkpoints\":false"), "ready line: v2 prefix_checkpoints off by default");
    const std::string ready_on = sv::format_ready(4u, 8u, true, true);
    check(has(ready_on, "\"prefix_checkpoints\":true") && has(ready_on, "\"continuous_batching\":true"),
          "ready line: v2 advertises prefix_checkpoints:true when enabled");
    const std::string ready_1slot = sv::format_ready(4u, 1u, true, true);
    check(has(ready_1slot, "\"prefix_checkpoints\":false"),
          "ready line: single-slot v2 keeps prefix_checkpoints:false");
    const std::string ready_env = sv::format_ready(4u, 8u, true);
    check(has(ready_env, sv::radix_checkpoints_env_enabled() ? "\"prefix_checkpoints\":true"
                                                             : "\"prefix_checkpoints\":false"),
          "ready line: default follows BANZ_DSV41_RADIX_CHECKPOINTS env");
}

// A sampled chat without a seed gets a fresh one from the core Inbox (the own loop's rule, host_row.hpp
// generate_unseeded_nonce), kept on the queued request so a rerun of a failed step draws the same tokens; two equal
// prompts without a seed draw apart. A client seed and a greedy chat stay as sent; has_seed stays the client's.
void test_inbox_fresh_seed() {
    std::vector<std::string> frames;
    sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                inbox(wire, true, false);
    const auto line = [](uint64_t id, const char* temp, const std::string& seed) {
        return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) +
               ",\"prompt_ids\":[10,11,12],\"max_tokens\":4,\"temperature\":" + temp + seed + "}";
    };
    inbox.line(line(1u, "0.8", ""));
    inbox.line(line(2u, "0.8", ""));
    inbox.line(line(3u, "0.8", ",\"seed\":0"));
    inbox.line(line(4u, "0.0", ""));
    std::vector<p3::StdioGenerateReq> got(4u);
    for (p3::StdioGenerateReq& r : got) check(inbox.try_next(r), "fresh seed: every request queued");
    check(got[0].sampling.seed != 0u && got[1].sampling.seed != 0u && got[0].sampling.seed != got[1].sampling.seed,
          "fresh seed: two equal sampled prompts without a seed get their own seeds (" +
              std::to_string(got[0].sampling.seed) + ", " + std::to_string(got[1].sampling.seed) + ")");
    check(!got[0].sampling.has_seed && !got[1].sampling.has_seed, "fresh seed: not marked as the client's");
    check(got[2].sampling.has_seed && got[2].sampling.seed == 0u, "fresh seed: a client seed (0) stays");
    check(got[3].sampling.seed == 0u, "fresh seed: a greedy chat gets none");
    check(frames.empty(), "fresh seed: no frame");
}

// Multi-slot fake BatchStepper supporting bit-exact in-HBM resume_slot for radix checkpoint tests.
class FakeCheckpointBatchStepper final : public sv::BatchStepper {
public:
    uint32_t                             trunc_room = 64u;
    std::vector<uint32_t>                reset_slots;
    std::vector<std::pair<uint32_t, uint64_t>> resume_calls;
    std::vector<std::pair<uint32_t, int32_t>>  stepped_slot_pos;

    uint32_t max_prefix_truncate_room() const override { return trunc_room; }

    bool reset_slot(uint32_t slot_id, std::string&) override {
        reset_slots.push_back(slot_id);
        return true;
    }

    bool resume_slot(uint32_t slot_id, std::span<const int32_t>, uint64_t committed,
                     bool, std::string&) override {
        resume_calls.push_back({slot_id, committed});
        return true;
    }

    bool step_batch(const std::vector<sv::BatchRow>& rows,
                    uint32_t,
                    bool,
                    std::vector<std::vector<float>>& logits_out,
                    std::string&) override {
        logits_out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            const sv::BatchRow& r = rows[i];
            stepped_slot_pos.push_back({r.slot_id, r.position});
            if (r.want_logits) {
                logits_out[i].assign(kVocab, 0.0f);
                const size_t next_tok = static_cast<size_t>((r.token + 1) % int32_t(kVocab));
                logits_out[i][next_tok] = 10.0f;
            }
        }
        return true;
    }

    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
};

std::string enqueue_v2(uint64_t id,
                       const std::vector<int32_t>& prompt,
                       uint32_t max_tokens,
                       const std::string& extra = "") {
    std::string ids;
    for (const int32_t t : prompt) ids += (ids.empty() ? "" : ",") + std::to_string(t);
    return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + ids +
           "],\"max_tokens\":" + std::to_string(max_tokens) + ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0" +
           ",\"min_p\":0.0,\"stop\":[],\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}" + extra +
           "}";
}

void drain_loop(sv::BatchLoop& loop, int max_ticks = 64) {
    for (int i = 0; i < max_ticks; ++i) {
        check(loop.tick(), "radix: tick ok");
        if (loop.scheduler().empty() && loop.pending_count() == 0u) break;
    }
}

bool any_frame_has(const std::vector<std::string>& frames, const std::string& a, const std::string& b = "") {
    for (const std::string& f : frames) {
        if (has(f, a) && (b.empty() || has(f, b))) return true;
    }
    return false;
}

// L4 step 4 hook 3: the second pass runs the loop tests with the core KV pool's copy attached (BANZ_CORE_KV_POOL=1);
// OnFault::kStop aborts the test at any fault (the core less strict than the serve, or rows that differ).
bool     g_core_kv   = false;
uint64_t g_kv_events = 0u;

using KvCopy = std::unique_ptr<ck::ExtentMirror>;

KvCopy attach_core_kv(sv::BatchLoop& loop, const sv::BatchStepper& stepper, const banz::dsv41::sched::SchedConfig& cfg) {
    std::string err;
    KvCopy      m = ck::make_mirror(g_core_kv ? "1" : nullptr, banz::dsv41::core_kv::shape(), cfg.max_slots, cfg.max_positions,
                                    stepper.max_prefix_truncate_room(), ck::OnFault::kStop, err);
    check(err.empty(), "core KV copy starts: " + err);
    loop.set_kv_events(m.get());
    return m;
}

void tally(const KvCopy& m) {
    if (m != nullptr) g_kv_events += m->stats().events;
}

// A tree verify from position 2 wrote 8 rows and kept 4 (the anchor and 3 drafts): rows 6, high mark 10.
void check_tree_rows(const KvCopy& m, const std::string& what) {
    if (m == nullptr) return;
    bool seen = false;
    for (uint32_t s = 0u; s < 4u; ++s) seen = seen || (m->extent(s).device_len == 6u && m->extent(s).high_mark == 10u);
    check(seen, what + ": core rows 6, high mark 10 (4 rejected tree rows)");
    tally(m);
}

// A stepper that steers (BANZ_CORE_STEER): it notes, for every row it is given, the chat slot's value at that step.
class FakeSteerStepper final : public sv::BatchStepper {
public:
    banz::core::steer::Chats          chats{2u, 7u};
    FakeCheckpointBatchStepper        card;
    std::vector<std::pair<int32_t, bool>> seen;  // a row's token and whether its chat is steered

    banz::core::steer::Chats* steering() override { return &chats; }
    uint32_t max_prefix_truncate_room() const override { return card.trunc_room; }
    bool     reset_slot(uint32_t s, std::string& err) override { return card.reset_slot(s, err); }
    bool     resume_slot(uint32_t s, std::span<const int32_t> t, uint64_t n, bool c, std::string& err) override {
        return card.resume_slot(s, t, n, c, err);
    }
    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t b, bool z, std::vector<std::vector<float>>& out,
                    std::string& err) override {
        for (const sv::BatchRow& r : rows) seen.push_back({r.token, chats.on(r.slot_id)});
        return card.step_batch(rows, b, z, out, err);
    }
    uint64_t free_hbm_bytes() const override { return card.free_hbm_bytes(); }
};

// The request's "steer" field reaches every row of its chat, prompt and decode alike, and a chat never starts on rows
// another steer state wrote.
void test_steer_field_reaches_every_row() {
    std::vector<std::string>        frames;
    sv::Wire                        wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                       inbox(wire, true, false);
    FakeSteerStepper                stepper;
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = 2u;
    cfg.max_positions = 256u;
    sv::BatchLoop              loop(stepper, wire, inbox, kVocab, cfg);
    std::vector<int32_t>       prompt = run_of(1, 100);
    const auto all = [&stepper](bool on) {
        return !stepper.seen.empty() && std::all_of(stepper.seen.begin(), stepper.seen.end(),
                                                    [on](const auto& s) { return s.second == on; });
    };
    const auto chat = [&](uint64_t id, const std::string& extra) {
        stepper.seen.clear();
        stepper.card.resume_calls.clear();
        inbox.line(enqueue_v2(id, prompt, 4u, extra));
        drain_loop(loop);
        prompt.push_back(int32_t(id) + 1);  // the next chat goes on from this one's prompt
    };
    chat(1u, ",\"steer\":false");
    check(all(false) && stepper.seen.size() >= 103u, "steer false: no prompt or decode row is steered");
    chat(2u, "");
    check(all(true) && stepper.card.resume_calls.empty(), "steer left out: every row is steered, none read from the plain chat");
    chat(3u, ",\"steer\":true");
    check(all(true) && stepper.card.resume_calls.size() == 1u, "steer true: goes on from the steered chat's rows");
    chat(4u, ",\"steer\":false");
    check(all(false), "steer false again: no row is steered");
    // With 2 slots and prefix reuse enabled, chat(2)/chat(3) stay on the steered slot so chat(4)
    // resumes chat(1)'s plain slot instead of being clobbered or reading steered rows.
    check(stepper.card.resume_calls.size() == 1u && stepper.card.resume_calls[0].first == 0u &&
              stepper.card.resume_calls[0].second == 100u,
          "steer false again (2 slots): resumes the plain chat slot without reading steered rows");
    chat(5u, ",\"steer\":false");
    check(all(false) && stepper.card.resume_calls.size() == 1u, "steer false twice: goes on from the plain chat's rows");
    frames.clear();
    inbox.line(enqueue_v2(6u, prompt, 1u, ",\"steer\":\"yes\""));
    check(any_frame_has(frames, "Invalid 'steer'"), "a steer field that is no true or false is refused");

    // 1-slot check: steer=false after steer=true must NEVER reuse the steered slot's rows.
    {
        std::vector<std::string>        frames1;
        sv::Wire                        wire1([&](const std::string& l) { frames1.push_back(l); });
        sv::Inbox                       inbox1(wire1, true, false);
        FakeSteerStepper                stepper1;
        banz::dsv41::sched::SchedConfig cfg1{};
        cfg1.max_slots     = 1u;
        cfg1.max_positions = 256u;
        sv::BatchLoop        loop1(stepper1, wire1, inbox1, kVocab, cfg1);
        std::vector<int32_t> prompt1 = run_of(1, 100);
        auto run1 = [&](uint64_t id, const std::string& extra) {
            stepper1.seen.clear();
            stepper1.card.resume_calls.clear();
            inbox1.line(enqueue_v2(id, prompt1, 4u, extra));
            drain_loop(loop1);
            prompt1.push_back(int32_t(id) + 1);
        };
        auto all1 = [&stepper1](bool on) {
            return !stepper1.seen.empty() && std::all_of(stepper1.seen.begin(), stepper1.seen.end(),
                                                         [on](const auto& s) { return s.second == on; });
        };
        run1(1u, ",\"steer\":true");
        check(all1(true) && stepper1.seen.size() >= 103u, "1-slot steer true: all rows steered");
        run1(2u, ",\"steer\":false");
        check(all1(false) && stepper1.card.resume_calls.empty() && stepper1.seen.size() >= 104u,
              "1-slot steer false after true: steered slot never reused, prompt read whole");
    }
}

void test_radix_checkpoints_pin_reuse_evict_lru() {
    std::vector<std::string> frames;
    sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });

    // 1) Opt-in guard: when disabled (default), evict_slot returns a non-fatal error.
    {
        sv::Inbox inbox_off(wire, true, false);
        inbox_off.line("{\"cmd\":\"evict_slot\",\"checkpoint_id\":1,\"cmd_seq\":5}");
        check(frames.size() == 1u && has(frames[0], "\"event\":\"error\"") &&
                  has(frames[0], "\"cmd_seq\":5") && has(frames[0], "prefix checkpoints not enabled") &&
                  !has(frames[0], "\"fatal\":true"),
              "radix off: evict_slot refused with non-fatal cmd_seq error");
        frames.clear();
    }

    // 2) Enabled 2-slot BatchLoop: pin checkpoints on slots 0 and 1 without clobbering.
    sv::Inbox                   inbox(wire, true, true);
    FakeCheckpointBatchStepper  stepper;
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = 2u;
    cfg.max_positions = 256u;
    sv::BatchLoop loop(stepper, wire, inbox, kVocab, cfg);
    check(loop.radix_checkpoints_enabled(), "radix on: BatchLoop inherits checkpoints_enabled");

    const std::vector<int32_t> prompt_a = {10, 11, 12, 13, 14, 15, 16, 17};
    const std::vector<int32_t> prompt_b = {50, 51, 52, 53, 54, 55, 56, 57};

    // Req 1 -> pins checkpoint 1 on slot 0.
    inbox.line(enqueue_v2(1u, prompt_a, 2u));
    drain_loop(loop);
    check(loop.slot_checkpoint_id(0u) == 1ULL && loop.slot_checkpoint_id(1u) == 0ULL,
          "radix pin: req 1 pins checkpoint 1 on slot 0");
    check(any_frame_has(frames, "\"event\":\"done\"", "\"checkpoint_id\":1") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"checkpoint_tokens\":8") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"slot_id\":0"),
          "radix pin: done frame reports checkpoint_id=1, checkpoint_tokens=8, slot_id=0");

    // Req 2 (unrelated) -> chooses unpinned slot 1 so slot 0 stays pinned, zero evictions!
    frames.clear();
    inbox.line(enqueue_v2(2u, prompt_b, 2u));
    drain_loop(loop);
    check(loop.slot_checkpoint_id(0u) == 1ULL && loop.slot_checkpoint_id(1u) == 2ULL,
          "radix pin: req 2 preserves slot 0 pin and pins checkpoint 2 on slot 1");
    check(!any_frame_has(frames, "\"event\":\"checkpoint_evicted\""),
          "radix pin: cold req 2 emits no checkpoint_evicted when an unpinned slot is free");
    check(any_frame_has(frames, "\"event\":\"done\"", "\"checkpoint_id\":2") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"slot_id\":1"),
          "radix pin: req 2 done reports checkpoint_id=2 on slot 1");

    // 3) Reuse hit via `checkpoint_id`: extend prompt_b by 4 tokens -> resumes slot 1 at pos 8!
    frames.clear();
    stepper.reset_slots.clear();
    stepper.resume_calls.clear();
    stepper.stepped_slot_pos.clear();
    std::vector<int32_t> prompt_b_ext = prompt_b;
    prompt_b_ext.insert(prompt_b_ext.end(), {58, 59, 60, 61});
    inbox.line(enqueue_v2(3u, prompt_b_ext, 2u, ",\"checkpoint_id\":2,\"checkpoint_tokens\":8,\"slot_affinity\":1"));
    drain_loop(loop);
    check(stepper.reset_slots.empty(), "radix reuse: no reset_slot on checkpoint hit");
    check(stepper.resume_calls.size() == 1u && stepper.resume_calls[0].first == 1u &&
              stepper.resume_calls[0].second == 8u,
          "radix reuse: resume_slot called on slot 1 at committed=8");
    check(!stepper.stepped_slot_pos.empty() && stepper.stepped_slot_pos.front().first == 1u &&
              stepper.stepped_slot_pos.front().second == 8,
          "radix reuse: prefill starts at position 8 (0..7 skipped)");
    check(any_frame_has(frames, "\"event\":\"checkpoint_evicted\"", "\"checkpoint_ids\":[2]"),
          "radix reuse: emits checkpoint_evicted for consumed parent checkpoint 2");
    check(any_frame_has(frames, "\"event\":\"done\"", "\"cached_tokens\":8") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"prefix_prefill_skipped\":true") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"checkpoint_id\":3") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"checkpoint_tokens\":12"),
          "radix reuse: done reports cached_tokens=8, prefix_prefill_skipped=true, new checkpoint_id=3");
    check(loop.slot_checkpoint_id(1u) == 3ULL && loop.slot_checkpoint_id(0u) == 1ULL,
          "radix reuse: slot 1 updated to checkpoint 3 while slot 0 keeps checkpoint 1");

    // 4) Exact-prompt reuse hit via `parent_checkpoint_id` + explicit `checkpoint_id` pin (99)!
    frames.clear();
    stepper.reset_slots.clear();
    stepper.resume_calls.clear();
    stepper.stepped_slot_pos.clear();
    inbox.line(enqueue_v2(4u, prompt_a, 1u, ",\"parent_checkpoint_id\":1,\"checkpoint_id\":99"));
    drain_loop(loop);
    check(stepper.reset_slots.empty() && stepper.stepped_slot_pos.empty(),
          "radix exact hit: zero prefill/decode rows stepped for 1-token exact prompt hit");
    check(any_frame_has(frames, "\"event\":\"checkpoint_evicted\"", "\"checkpoint_ids\":[1]"),
          "radix exact hit: emits checkpoint_evicted for consumed parent checkpoint 1");
    check(any_frame_has(frames, "\"event\":\"done\"", "\"cached_tokens\":8") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"prefix_prefill_skipped\":true") &&
              any_frame_has(frames, "\"event\":\"done\"", "\"checkpoint_id\":99"),
          "radix exact hit: done reports cached_tokens=8 and explicit checkpoint_id=99");
    check(loop.slot_checkpoint_id(0u) == 99ULL, "radix exact hit: slot 0 pinned as checkpoint 99");

    // 5) `checkpoint_evicted` LRU emission when all slots are pinned:
    // Slot 1 holds checkpoint 3 (older LRU seq=3), slot 0 holds checkpoint 99 (newer LRU seq=4).
    // Submitting unrelated prompt_c must evict slot 1 (checkpoint 3) with reason "lru"!
    frames.clear();
    const std::vector<int32_t> prompt_c = {90, 91, 92, 93, 94, 95, 96, 97};
    inbox.line(enqueue_v2(5u, prompt_c, 2u));
    drain_loop(loop);
    check(any_frame_has(frames, "\"event\":\"checkpoint_evicted\"", "\"checkpoint_ids\":[3]") &&
              any_frame_has(frames, "\"event\":\"checkpoint_evicted\"", "\"reason\":\"lru\""),
          "radix lru: emits checkpoint_evicted([3], lru) when reclaiming oldest pinned slot");
    check(loop.slot_checkpoint_id(0u) == 99ULL && loop.slot_checkpoint_id(1u) == 100ULL,
          "radix lru: slot 0 keeps 99, slot 1 now holds checkpoint 100");

    // 6) `evict_idle_slot` (offload_to_ddr=true) + `evict_slot` commands (live, tombstoned, invalid, unknown).
    // Without a host RAM tier nothing is offloaded, and the runner says so instead of answering slot_offloaded.
    frames.clear();
    inbox.line("{\"cmd\":\"evict_idle_slot\",\"checkpoint_id\":100,\"slot_affinity\":1,\"offload_to_ddr\":true,\"cmd_seq\":20}");
    inbox.line("{\"cmd\":\"evict_slot\",\"checkpoint_id\":99,\"cmd_seq\":21}");
    inbox.line("{\"cmd\":\"evict_slot\",\"checkpoint_id\":3,\"cmd_seq\":22}"); // tombstoned by LRU!
    inbox.line("{\"cmd\":\"evict_slot\",\"checkpoint_id\":0,\"cmd_seq\":23}"); // invalid wildcard 0
    inbox.line("{\"cmd\":\"evict_slot\",\"checkpoint_id\":77777,\"cmd_seq\":24}"); // unknown
    check(loop.tick(), "radix evict: tick processes queued evict commands");
    check(any_frame_has(frames, "\"event\":\"error\"", "\"cmd_seq\":20") &&
              !any_frame_has(frames, "\"event\":\"slot_offloaded\"", "\"checkpoint_id\":100"),
          "radix evict_idle_slot: refused with cmd_seq=20 while host RAM holds nothing of the chat");
    check(any_frame_has(frames, "\"event\":\"slot_evicted\"", "\"checkpoint_id\":99") &&
              any_frame_has(frames, "\"event\":\"slot_evicted\"", "\"cmd_seq\":21"),
          "radix evict_slot: live checkpoint 99 acked with slot_evicted and cmd_seq=21");
    check(loop.slot_checkpoint_id(0u) == 0ULL && loop.slot_checkpoint_id(1u) == 100ULL,
          "radix evict_slot: slot 0 cleared while slot 1 keeps id 100 and its KV");
    check(any_frame_has(frames, "\"event\":\"slot_evicted\"", "\"checkpoint_id\":3") &&
              any_frame_has(frames, "\"event\":\"slot_evicted\"", "\"cmd_seq\":22"),
          "radix evict_slot: already LRU-evicted tombstone 3 acked idempotently");
    check(any_frame_has(frames, "\"event\":\"error\"", "\"cmd_seq\":23") &&
              any_frame_has(frames, "\"event\":\"error\"", "\"cmd_seq\":24"),
          "radix evict_slot: checkpoint_id=0 and unknown id emit non-fatal cmd_seq errors");

    // 7) After evict_slot(99), requesting checkpoint_id=99 misses and performs full prefill (reset_slot).
    frames.clear();
    stepper.reset_slots.clear();
    stepper.resume_calls.clear();
    inbox.line(enqueue_v2(6u, prompt_a, 2u, ",\"checkpoint_id\":99"));
    drain_loop(loop);
    check(stepper.reset_slots.size() == 1u && stepper.reset_slots[0] == 0u && stepper.resume_calls.empty(),
          "radix post-evict: evicted checkpoint 99 misses and resets slot 0");
    check(any_frame_has(frames, "\"event\":\"done\"", "\"prefix_prefill_skipped\":false"),
          "radix post-evict: done reports prefix_prefill_skipped=false after eviction");
}

// A crew whose step a rank refused twice (banz/core/step_rerun.hpp): the first step that holds every one of `chats`
// slots fails with last_step_refused() set and both counts up; `stood` instead counts a rerun that stood.
class FakeRefusingStepper final : public sv::BatchStepper {
public:
    uint32_t                   chats   = 1u;
    bool                       stood   = false;
    bool                       refused = false;  // the refusal is spent
    bool                       refused_now = false;
    std::vector<uint32_t>      refused_slots;
    banz::core::rerun::Counts  counts{};

    bool reset_slot(uint32_t, std::string&) override { return true; }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
    bool last_step_refused() const override { return refused_now; }
    banz::core::rerun::Counts step_rerun_counts() const override { return counts; }

    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& logits_out,
                    std::string& err) override {
        refused_now = false;
        std::vector<uint32_t> slots;
        for (const sv::BatchRow& r : rows) {
            if (std::find(slots.begin(), slots.end(), r.slot_id) == slots.end()) slots.push_back(r.slot_id);
        }
        if (!refused && slots.size() == chats) {
            refused = true;
            ++counts.reruns;
            if (!stood) {
                ++counts.refused_twice;
                refused_now   = true;
                refused_slots = slots;
                return (err = "live step: non-finite router weights on rank 1 at layer 3, row 0", false);
            }
        }
        logits_out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_logits) continue;
            logits_out[i].assign(kVocab, 0.0f);
            logits_out[i][size_t(rows[i].token + 1) % kVocab] = 10.0f;
        }
        return true;
    }
};

size_t frames_with(const std::vector<std::string>& frames, const std::string& a, const std::string& b = "") {
    size_t n = 0u;
    for (const std::string& f : frames) n += (has(f, a) && (b.empty() || has(f, b))) ? 1u : 0u;
    return n;
}

// `chats` chats on as many slots and one more waiting: a step refused twice ends exactly the chats of that step with
// an error frame, the loop goes on, the waiting chat runs to its end, and a step_rerun frame carries the counts.
void test_refused_step_fails_only_its_chats(uint32_t chats) {
    const std::string               tag = "refused step, " + std::to_string(chats) + " chats: ";
    std::vector<std::string>        frames;
    sv::Wire                        wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                       inbox(wire, true, false);
    FakeRefusingStepper             stepper;
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = chats;
    cfg.max_positions = 1024u;
    stepper.chats     = chats;
    sv::BatchLoop loop(stepper, wire, inbox, kVocab, cfg);
    for (uint32_t c = 0u; c <= chats; ++c) inbox.line(enqueue_v2(c + 1u, {10, 11, 12, int32_t(13 + c)}, 6u));
    drain_loop(loop, 400);
    check(stepper.refused && stepper.refused_slots.size() == chats, tag + "the refused step held every chat");
    size_t errors = 0u;
    for (uint32_t c = 0u; c < chats; ++c) {
        errors += frames_with(frames, "\"req_id\":" + std::to_string(c + 1u) + ",", "refused twice");
    }
    const std::string waiting = "\"req_id\":" + std::to_string(chats + 1u) + ",";
    check(errors == chats, tag + "each chat of the step gets one error frame naming the refusal");
    check(frames_with(frames, waiting, "\"event\":\"done\"") == 1u && frames_with(frames, waiting, "error") == 0u,
          tag + "the waiting chat goes on to its end");
    check(frames_with(frames, "\"event\":\"step_rerun\"", "\"reruns\":1,\"refused_twice\":1") == 1u,
          tag + "one step_rerun frame with the counts");
}

// A rerun that stood: nothing fails, the chat ends as usual, and the frame counts the rerun alone.
void test_stood_rerun_only_counts() {
    std::vector<std::string>        frames;
    sv::Wire                        wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                       inbox(wire, true, false);
    FakeRefusingStepper             stepper;
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = 1u;
    cfg.max_positions = 1024u;
    stepper.stood     = true;
    sv::BatchLoop loop(stepper, wire, inbox, kVocab, cfg);
    inbox.line(enqueue_v2(1u, {10, 11, 12, 13}, 6u));
    drain_loop(loop);
    check(frames_with(frames, "\"event\":\"done\"") == 1u && frames_with(frames, "error") == 0u,
          "stood rerun: the chat ends with no error");
    check(frames_with(frames, "\"event\":\"step_rerun\"", "\"reruns\":1,\"refused_twice\":0") == 1u,
          "stood rerun: one step_rerun frame counting the rerun");
}

// Each row's logits peak at token + 1, except the rows of the chat whose prompt ends in `nan_key` from position
// `nan_from` on: all NaN (a draw with no finite value).
class FakeNanStepper final : public sv::BatchStepper {
public:
    int32_t                           nan_key  = 0;
    int32_t                           nan_from = 0;
    std::vector<int32_t>              key_of_slot = std::vector<int32_t>(32u, -1);

    bool reset_slot(uint32_t, std::string&) override { return true; }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& logits_out,
                    std::string&) override {
        logits_out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            const sv::BatchRow& r = rows[i];
            if (r.position == 3) key_of_slot[r.slot_id] = r.token;
            if (!r.want_logits) continue;
            const bool nan = key_of_slot[r.slot_id] == nan_key && r.position >= nan_from;
            logits_out[i].assign(kVocab, nan ? std::numeric_limits<float>::quiet_NaN() : 0.0f);
            if (!nan) logits_out[i][size_t(r.token + 1) % kVocab] = 10.0f;
        }
        return true;
    }
};

// `chats` chats, one of them (the second) draws a row with no finite value at its third token: only that chat ends,
// with one error frame naming the non-finite row; the loop goes on and every other chat (and one waiting) ends done.
void test_non_finite_draw_ends_only_its_chat(uint32_t chats) {
    const std::string               tag = "non-finite draw, " + std::to_string(chats) + " chats: ";
    std::vector<std::string>        frames;
    sv::Wire                        wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                       inbox(wire, true, false);
    FakeNanStepper                  stepper;
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = chats;
    cfg.max_positions = 1024u;
    const uint32_t bad = chats > 1u ? 2u : 1u;
    stepper.nan_key    = int32_t(12 + bad);
    stepper.nan_from   = 5;
    sv::BatchLoop loop(stepper, wire, inbox, kVocab, cfg);
    for (uint32_t c = 1u; c <= chats + 1u; ++c) inbox.line(enqueue_v2(c, {10, 11, 12, int32_t(12 + c)}, 6u));
    bool ticks_ok = true;
    for (int i = 0; i < 400 && (!loop.scheduler().empty() || loop.pending_count() != 0u || i == 0); ++i) {
        ticks_ok = loop.tick() && ticks_ok;
    }
    check(ticks_ok, tag + "every tick goes on");
    const std::string bad_id = "\"req_id\":" + std::to_string(bad) + ",";
    check(frames_with(frames, bad_id, "non-finite") == 1u && frames_with(frames, bad_id, "\"event\":\"done\"") == 0u,
          tag + "the chat with the non-finite row gets one error frame");
    for (uint32_t c = 1u; c <= chats + 1u; ++c) {
        if (c == bad) continue;
        const std::string id = "\"req_id\":" + std::to_string(c) + ",";
        check(frames_with(frames, id, "\"event\":\"done\"") == 1u && frames_with(frames, id, "error") == 0u,
              tag + "chat " + std::to_string(c) + " goes on to its end");
    }
}

// A stepper with a host RAM tier whose copies are done by the next order.
class FakeHostStepper final : public sv::BatchStepper {
public:
    banz::dsv41::kvhost::Store        store;
    std::vector<uint64_t>             resumed_at;
    std::vector<std::vector<int32_t>> tails;

    FakeHostStepper() { store.init(2u, 64u, 5u, 2176u, 4u); }
    banz::dsv41::kvhost::Store* kv_host() override { return &store; }
    uint32_t kv_page(uint32_t slot_id, uint32_t p) const override { return slot_id * 64u + p; }
    bool     kv_host_pump(std::string&) override { return finish_copies(); }
    uint32_t max_prefix_truncate_room() const override { return 1024u; }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
    bool     reset_slot(uint32_t, std::string&) override { return true; }
    bool     resume_slot(uint32_t, std::span<const int32_t> tail, uint64_t committed, bool, std::string&) override {
        resumed_at.push_back(committed);
        tails.emplace_back(tail.begin(), tail.end());
        return true;
    }
    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& logits_out,
                    std::string&) override {
        logits_out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_logits) continue;
            logits_out[i].assign(kVocab, 0.0f);
            logits_out[i][size_t(rows[i].token + 1) % kVocab] = 10.0f;
        }
        return finish_copies();
    }

private:
    bool finish_copies() {
        store.retire({store.queues()[0].end(), store.queues()[1].end()});
        return true;
    }
};

// Three chats on two slots: the first is evicted, and its next turn comes back from host RAM instead of a full prefill.
void test_host_tier_brings_a_chat_back() {
    std::vector<std::string>        frames;
    sv::Wire                        wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                       inbox(wire, true, false);
    FakeHostStepper                 stepper;
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = 2u;
    cfg.max_positions = 1024u;
    sv::BatchLoop loop(stepper, wire, inbox, kVocab, cfg);
    const KvCopy  kv     = attach_core_kv(loop, stepper, cfg);
    const auto    prompt = [](int32_t seed) {
        std::vector<int32_t> ids(300u);
        for (size_t i = 0u; i < ids.size(); ++i) ids[i] = (int32_t(i) * 7 + seed) % 50 + 10;
        return ids;
    };
    for (int32_t chat = 0; chat < 3; ++chat) {
        inbox.line(enqueue_v2(uint64_t(chat) + 1u, prompt(chat), 2u));
        drain_loop(loop);
    }
    check(stepper.resumed_at.empty() && stepper.store.stats().saved_pages == 6u, "host tier: two full pages a chat are saved");
    frames.clear();
    std::vector<int32_t> next = prompt(0);
    next.insert(next.end(), {70, 71, 72, 73});
    inbox.line(enqueue_v2(9u, next, 2u));
    drain_loop(loop);
    check(stepper.store.stats().restores == 1u && stepper.resumed_at == std::vector<uint64_t>{256u},
          "host tier: the evicted chat resumes at its last full page");
    check(!stepper.tails.empty() && std::equal(stepper.tails[0].begin(), stepper.tails[0].end(), next.begin() + 249),
          "host tier: the n-gram look back is the prompt's own tokens");
    check(any_frame_has(frames, "\"event\":\"done\"", "\"cached_tokens\":256"), "host tier: done reports 256 cached tokens");
    tally(kv);
}

// Window rings as the card holds them: which position each ring row was last fed for, -1 when nobody knows. A step row
// reads the 128 rows before it; one that holds another position is a stale read.
class FakeRingStepper final : public sv::BatchStepper {
public:
    static constexpr uint32_t   kRing = 512u, kWindow = 128u, kSlots = 2u;
    banz::dsv41::kvhost::Store  store;
    std::vector<uint64_t>       resumed_at;
    size_t                      stale = 0u;
    banz::core::PromptLadder          ladder{};      // what prompt_ladder() gives (empty: none)
    uint32_t                          piece = 0u;    // prompt_piece_rows()
    std::vector<std::vector<std::pair<int32_t, int32_t>>> ladder_ends;  // a chat's rows: {position, ladder_end}
    std::vector<int32_t>                                  ladder_froms;  // a chat's first row's ladder_from
    struct Piece {
        uint32_t step, slot, rows;
        int32_t  first;
    };
    std::vector<Piece> pieces;  // each step's run of rows a slot (BANZ_CORE_SOLO_PIECE tests)
    uint32_t           steps = 0u;

    FakeRingStepper() { store.init(kSlots, 64u, 5u, kRing, 4u); }
    banz::dsv41::kvhost::Store* kv_host() override { return &store; }
    uint32_t kv_page(uint32_t slot_id, uint32_t p) const override { return slot_id * 64u + p; }
    bool     kv_host_pump(std::string&) override { return finish_copies(); }
    uint32_t max_prefix_truncate_room() const override { return kRing - kWindow - 16u; }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
    banz::core::PromptLadder prompt_ladder() const override { return ladder; }
    uint32_t                 prompt_piece_rows() const override { return piece; }
    bool     reset_slot(uint32_t slot, std::string&) override {
        fed_[slot].fill(-1);
        ladder_ends.emplace_back();
        return true;
    }
    bool resume_slot(uint32_t, std::span<const int32_t>, uint64_t committed, bool, std::string&) override {
        resumed_at.push_back(committed);
        ladder_ends.emplace_back();
        return true;
    }
    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& logits_out,
                    std::string&) override {
        logits_out.assign(rows.size(), {});
        ++steps;
        for (size_t i = 0u; i < rows.size(); ++i) {
            const bool same_run = i > 0u && rows[i - 1u].slot_id == rows[i].slot_id;
            if (same_run) ++pieces.back().rows;
            else pieces.push_back(Piece{steps, rows[i].slot_id, 1u, rows[i].position});
            feed(fed_[rows[i].slot_id], rows[i].position);
            if (!ladder_ends.empty()) {
                if (ladder_ends.back().empty()) ladder_froms.push_back(rows[i].ladder_from);
                ladder_ends.back().push_back({rows[i].position, rows[i].ladder_end});
            }
            if (!rows[i].want_logits) continue;
            logits_out[i].assign(kVocab, 0.0f);
            logits_out[i][size_t(rows[i].token + 1) % kVocab] = 10.0f;
        }
        return finish_copies();
    }

private:
    using Ring = std::array<int32_t, kRing>;

    void feed(Ring& ring, int32_t position) {
        ring[size_t(position) % kRing] = position;
        for (int32_t q = std::max(0, position - int32_t(kWindow) + 1); q <= position; ++q) {
            stale += ring[size_t(q) % kRing] != q ? 1u : 0u;
        }
    }
    bool finish_copies() {
        for (const banz::dsv41::kvhost::Job& j : store.queues()[1].jobs) {
            for (uint32_t q = j.end - std::min(j.end, kWindow); q < j.end; ++q) fed_[j.slot][q % kRing] = int32_t(q);
        }
        store.retire({store.queues()[0].end(), store.queues()[1].end()});
        return true;
    }

    std::array<Ring, kSlots> fed_{};
};

// `shared` tokens every such prompt begins with, then `own` tokens of chat `seed`.
std::vector<int32_t> branch(uint32_t shared, uint32_t own, int32_t seed) {
    std::vector<int32_t> ids(shared + own);
    for (size_t i = 0u; i < ids.size(); ++i) ids[i] = (int32_t(i) * 7 + (i < shared ? 0 : seed)) % 50 + 10;
    return ids;
}

// `extras[i]` (when given) is added to prompt i's enqueue line; `setup` (when set) runs on the loop once it is made.
void run_prompts(FakeRingStepper& stepper, const std::vector<std::vector<int32_t>>& prompts,
                 const std::vector<std::string>& extras = {},
                 const std::function<void(sv::BatchLoop&)>& setup = nullptr) {
    sv::Wire                        wire([](const std::string&) {});
    sv::Inbox                       inbox(wire, true, false);
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = FakeRingStepper::kSlots;
    cfg.max_positions = 1200u;
    sv::BatchLoop loop(stepper, wire, inbox, kVocab, cfg);
    const KvCopy  kv = attach_core_kv(loop, stepper, cfg);
    if (setup) setup(loop);
    for (size_t i = 0u; i < prompts.size(); ++i) {
        inbox.line(enqueue_v2(i + 1u, prompts[i], 2u, i < extras.size() ? extras[i] : std::string{}));
        drain_loop(loop);
    }
    tally(kv);
}

void test_a_second_cut_reads_no_row_of_the_longer_chat() {
    FakeRingStepper stepper;
    run_prompts(stepper, {branch(600u, 360u, 1), branch(600u, 10u, 2), branch(596u, 10u, 3)});
    check(stepper.resumed_at == std::vector<uint64_t>{600u, 596u}, "two cuts: a cut the ring still holds resumes");
    check(stepper.stale == 0u, "two cuts: no stale ring row at 596");

    FakeRingStepper deeper;
    run_prompts(deeper, {branch(600u, 360u, 1), branch(600u, 10u, 2), branch(300u, 10u, 3)});
    check(deeper.stale == 0u, "two cuts: " + std::to_string(deeper.stale) + " stale ring rows after a cut to 300");
}

void test_a_cut_below_a_restored_window_reads_no_unknown_row() {
    FakeRingStepper stepper;
    std::vector<int32_t> next = branch(0u, 300u, 1);
    next.insert(next.end(), {70, 71, 72, 73});
    std::vector<int32_t> cut(next.begin(), next.begin() + 200);
    cut.insert(cut.end(), {80, 81, 82, 83});
    run_prompts(stepper, {branch(0u, 300u, 1), branch(0u, 300u, 2), branch(0u, 300u, 3), next, cut});
    check(!stepper.resumed_at.empty() && stepper.resumed_at[0] == 256u, "restored window: the chat comes back at 256");
    check(stepper.stale == 0u, "restored window: " + std::to_string(stepper.stale) + " unknown ring rows after a cut to 200");
}

// Fake BatchStepper spying on BatchRow tree metadata, compact_tree_kv calls, and rollback calls.
class FakeSpecBatchStepper final : public sv::BatchStepper {
public:
    std::function<int32_t(const sv::BatchRow&)> target_next = [](const sv::BatchRow& r) { return r.token + 1; };
    std::vector<sv::BatchRow>                   last_rows;
    uint32_t                                    last_bucket = 0u;
    struct CompactRecord {
        uint32_t                               slot_id  = 0u;
        int32_t                                root_pos = 0;
        std::vector<sv::mtp::KvCompactMove>    moves;
    };
    struct RollbackRecord {
        uint32_t             slot_id   = 0u;
        uint64_t             committed = 0u;
        std::vector<int32_t> tail;
    };
    std::vector<CompactRecord>  compacts;
    std::vector<RollbackRecord> rollbacks;

    uint32_t max_verify_depth() const override { return 15u; }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }

    bool reset_slot(uint32_t, std::string&) override { return true; }

    bool rollback_slot(uint32_t slot_id, std::span<const int32_t> tail, uint64_t committed, std::string&) override {
        rollbacks.push_back(RollbackRecord{slot_id, committed, std::vector<int32_t>(tail.begin(), tail.end())});
        return true;
    }

    bool compact_tree_kv(uint32_t slot_id, int32_t root_pos,
                         std::span<const sv::mtp::KvCompactMove> moves, std::string&) override {
        compacts.push_back(
            CompactRecord{slot_id, root_pos, std::vector<sv::mtp::KvCompactMove>(moves.begin(), moves.end())});
        return true;
    }

    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool,
                    std::vector<std::vector<float>>& logits_out, std::string&) override {
        last_rows   = rows;
        last_bucket = padded_bucket;
        logits_out.assign(rows.size(), {});
        for (size_t i = 0u; i < rows.size(); ++i) {
            if (!rows[i].want_logits) continue;
            logits_out[i].assign(256u, -5.0f);
            const int32_t tok = target_next(rows[i]);
            if (tok >= 0 && size_t(tok) < logits_out[i].size()) logits_out[i][size_t(tok)] = 10.0f;
        }
        return true;
    }

    bool step_batch_reduced(const std::vector<sv::BatchRow>& rows, uint32_t padded_bucket, bool,
                            std::vector<std::vector<float>>& logits_out, std::vector<int32_t>& greedy_out,
                            std::vector<sv::TopkRow>& topk_out, std::string&) override {
        last_rows   = rows;
        last_bucket = padded_bucket;
        logits_out.assign(rows.size(), {});
        greedy_out.assign(rows.size(), -1);
        topk_out.assign(rows.size(), sv::TopkRow{});
        for (size_t i = 0u; i < rows.size(); ++i) {
            const int32_t tok = target_next(rows[i]);
            if (rows[i].want_greedy) greedy_out[i] = tok;
            if (rows[i].want_logits) {
                logits_out[i].assign(256u, -5.0f);
                if (tok >= 0 && size_t(tok) < logits_out[i].size()) logits_out[i][size_t(tok)] = 10.0f;
            }
        }
        return true;
    }
};

// Fake DraftSource capable of returning branched trees or per-slot confidence vectors and spying on DraftReq/CommitReq.
class FakeTreeConfDrafter final : public sv::DraftSource {
public:
    bool                             emit_depth0_tree = false;
    std::vector<sv::DraftReq>        last_reqs;
    std::vector<sv::CommitReq>       all_commits;
    std::function<sv::DraftOut(const sv::DraftReq&)> custom_draft;

    bool draft(uint32_t, int32_t, int32_t anchor, uint32_t depth, std::vector<int32_t>& out, std::string&) override {
        out.clear();
        for (uint32_t i = 0u; i < depth; ++i) out.push_back(anchor + int32_t(i + 1u));
        return true;
    }

    bool commit(uint32_t slot, int32_t p, uint32_t kept, std::string&) override {
        all_commits.push_back(sv::CommitReq{slot, p, kept, false, {}});
        return true;
    }

    bool draft_batch(const std::vector<sv::DraftReq>& reqs, std::vector<sv::DraftOut>& outs, std::string&) override {
        last_reqs = reqs;
        outs.assign(reqs.size(), sv::DraftOut{});
        for (size_t i = 0u; i < reqs.size(); ++i) {
            const sv::DraftReq& r = reqs[i];
            if (custom_draft) {
                outs[i] = custom_draft(r);
                continue;
            }
            if (emit_depth0_tree && r.allow_tree) {
                sv::mtp::DraftTree t{};
                t.kind  = sv::mtp::TreeSplitKind::Depth0;
                t.nodes = {
                    {r.anchor, -1, 0u, 0u},  // 0: root
                    {20,        0, 1u, 0u},  // 1: Branch A
                    {21,        1, 2u, 0u},  // 2
                    {22,        2, 3u, 0u},  // 3
                    {23,        3, 4u, 0u},  // 4
                    {50,        0, 1u, 0u},  // 5: Branch B
                    {51,        5, 2u, 0u},  // 6
                    {52,        6, 3u, 0u},  // 7
                };
                sv::mtp::compute_tree_masks(t);
                for (size_t j = 1u; j < t.nodes.size(); ++j) outs[i].tokens.push_back(t.nodes[j].token);
                outs[i].tree = std::move(t);
            } else {
                const uint32_t n = r.max_depth > 0u ? r.max_depth : r.depth;
                for (uint32_t j = 0u; j < n; ++j) outs[i].tokens.push_back(r.anchor + int32_t(j + 1u));
            }
        }
        return true;
    }

    bool commit_batch(const std::vector<sv::CommitReq>& reqs, std::string&) override {
        for (const sv::CommitReq& c : reqs) all_commits.push_back(c);
        return true;
    }
};

void test_serve_tree_branch_a_and_b_and_conf_gate() {
    // 1) Branch A wins: ZERO compact_tree_kv calls, exact BatchRow rope_position + tree_meta, exact token output.
    {
        std::vector<std::string> frames;
        sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
        sv::Inbox                inbox(wire, true, false);
        FakeSpecBatchStepper     stepper;
        FakeTreeConfDrafter      drafter;
        drafter.emit_depth0_tree = true;

        // Prompt ends at token 9 -> prefill emits token 10 (anchor at pos 2).
        // Tree verify: node 0 (anchor=10) -> target emits 20 (Branch A!), 20->21, 21->22, 22->99 (bonus).
        stepper.target_next = [](const sv::BatchRow& r) -> int32_t {
            if (r.token == 9) return 10;
            if (r.token == 10) return 20;
            if (r.token == 20) return 21;
            if (r.token == 21) return 22;
            if (r.token == 22) return 99;
            return 100;
        };

        sv::mtp::MtpConfig mcfg{};
        mcfg.mode         = sv::mtp::MtpMode::Auto;
        mcfg.tree_enabled = true;
        sv::SpecDecoder spec(stepper, drafter, mcfg, sv::spec_switches());
        spec.set_suffix_enabled(false);

        banz::dsv41::sched::SchedConfig scfg{};
        scfg.max_slots     = 4u;
        scfg.max_positions = 256u;
        sv::BatchLoop loop(stepper, wire, inbox, 256u, scfg);
        loop.set_speculation(&spec);
        const KvCopy kv = attach_core_kv(loop, stepper, scfg);

        inbox.line(enqueue_v2(101u, {8, 9}, 5u));
        check(loop.tick(), "tree A: prefill tick ok");
        check(loop.tick(), "tree A: verify tick ok");
        check(stepper.last_rows.size() == 8u, "tree A: emitted 8 tree verify rows (fits b=8)");
        check(stepper.last_bucket == 8u, "tree A: bucket promoted to b=8");
        if (stepper.last_rows.size() == 8u) {
            check(stepper.last_rows[5].position == 7 && stepper.last_rows[5].rope_position == 3 &&
                      stepper.last_rows[5].tree_meta == banz::dsv41::mtp::pack_tree_meta(5u, 0x21u),
                  "tree A: node 5 carries physical pos P+5, logical rope_position P+1, and tree_meta (5<<16)|0x21");
        }
        check(stepper.compacts.empty(), "tree A: ZERO compact_tree_kv calls when Branch A wins");
        check(spec.stats().tree_verifies == 1u && spec.stats().tree_branch_b_wins == 0u,
              "tree A: stats recorded 1 tree verify, 0 Branch B wins");
        check(any_frame_has(frames, "\"tok\":20") && any_frame_has(frames, "\"tok\":21") &&
                  any_frame_has(frames, "\"tok\":22") && any_frame_has(frames, "\"tok\":99"),
              "tree A: emitted winning Branch A tokens 20,21,22 and bonus 99");
        check_tree_rows(kv, "tree A");
    }

    // 2) Branch B wins: compact_tree_kv called with [{5->1},{6->2},{7->3}], rollback & commit_batch carry winning state!
    {
        std::vector<std::string> frames;
        sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
        sv::Inbox                inbox(wire, true, false);
        FakeSpecBatchStepper     stepper;
        FakeTreeConfDrafter      drafter;
        drafter.emit_depth0_tree = true;

        // Node 0 (anchor=10) -> target emits 50 (Branch B!), 50->51, 51->52, 52->77 (bonus).
        stepper.target_next = [](const sv::BatchRow& r) -> int32_t {
            if (r.token == 9) return 10;
            if (r.token == 10) return 50;
            if (r.token == 50) return 51;
            if (r.token == 51) return 52;
            if (r.token == 52) return 77;
            return 100;
        };

        sv::mtp::MtpConfig mcfg{};
        mcfg.mode         = sv::mtp::MtpMode::Auto;
        mcfg.tree_enabled = true;
        sv::SpecDecoder spec(stepper, drafter, mcfg, sv::spec_switches());
        spec.set_suffix_enabled(false);

        banz::dsv41::sched::SchedConfig scfg{};
        scfg.max_slots     = 4u;
        scfg.max_positions = 256u;
        sv::BatchLoop loop(stepper, wire, inbox, 256u, scfg);
        loop.set_speculation(&spec);
        const KvCopy kv = attach_core_kv(loop, stepper, scfg);

        inbox.line(enqueue_v2(102u, {8, 9}, 6u));
        check(loop.tick(), "tree B: prefill tick ok");
        check(loop.tick(), "tree B: verify tick ok");
        check(stepper.compacts.size() == 1u, "tree B: compact_tree_kv invoked once for Branch B win");
        if (stepper.compacts.size() == 1u) {
            const auto& c = stepper.compacts[0];
            check(c.root_pos == 2 && c.moves.size() == 3u &&
                      c.moves[0].src_node == 5u && c.moves[0].dst_slot == 1u &&
                      c.moves[1].src_node == 6u && c.moves[1].dst_slot == 2u &&
                      c.moves[2].src_node == 7u && c.moves[2].dst_slot == 3u,
                  "tree B: exact KV compaction moves [5->1, 6->2, 7->3] at root_pos=2");
        }
        check(stepper.rollbacks.size() == 1u && stepper.rollbacks[0].committed == 6u,
              "tree B: rollback committed=6 (2 prompt + root + 3 Branch B drafts)");
        if (stepper.rollbacks.size() == 1u) {
            check(stepper.rollbacks[0].tail == std::vector<int32_t>({8, 9, 10, 50, 51, 52}),
                  "tree B: rollback tail carries winning Branch B tokens {8,9,10,50,51,52}");
        }
        check(!drafter.all_commits.empty() && drafter.all_commits.back().kv_copies.size() == 3u,
              "tree B: commit_batch receives exact 3 kv_copies for tap compaction");
        check(spec.stats().tree_verifies == 1u && spec.stats().tree_branch_b_wins == 1u,
              "tree B: stats recorded 1 tree verify, 1 Branch B win");
        check_tree_rows(kv, "tree B");
        check(any_frame_has(frames, "\"tok\":50") && any_frame_has(frames, "\"tok\":51") &&
                  any_frame_has(frames, "\"tok\":52") && any_frame_has(frames, "\"tok\":77"),
              "tree B: emitted winning Branch B tokens 50,51,52 and bonus 77");
    }

    // 3) B=24 confidence-gated multi-slot budget redistribution staying <= 96 verify rows & <= 72 draft rows!
    {
        std::vector<std::string> frames;
        sv::Wire                 wire([&](const std::string& l) { frames.push_back(l); });
        sv::Inbox                inbox(wire, true, false);
        FakeSpecBatchStepper     stepper;
        FakeTreeConfDrafter      drafter;

        // Slots 0..11: low confidence (P_cum drops below 0.12 at step 1 -> pruned to k=1).
        // Slots 12..23: high confidence (P_cum >= 0.60 through step 4 -> promoted up to k=5).
        drafter.custom_draft = [](const sv::DraftReq& r) {
            sv::DraftOut o;
            const uint32_t n = 5u;
            for (uint32_t j = 0u; j < n; ++j) o.tokens.push_back(r.anchor + int32_t(j + 1u));
            if (r.slot < 12u) {
                o.cum_probs = {0.30f, 0.08f, 0.02f, 0.01f, 0.005f};
            } else {
                o.cum_probs = {0.95f, 0.90f, 0.85f, 0.78f, 0.70f};
            }
            return o;
        };

        sv::mtp::MtpConfig mcfg{};
        mcfg.mode       = sv::mtp::MtpMode::Auto;
        mcfg.conf_gate  = true;
        mcfg.conf_min_p = 0.12f;
        mcfg.conf_high_p = 0.35f;
        sv::SpecDecoder spec(stepper, drafter, mcfg, sv::spec_switches());
        spec.set_suffix_enabled(false);

        banz::dsv41::sched::SchedConfig scfg{};
        scfg.max_slots     = 24u;
        scfg.max_positions = 256u;
        sv::BatchLoop loop(stepper, wire, inbox, 256u, scfg);
        loop.set_speculation(&spec);

        for (uint32_t i = 0u; i < 24u; ++i) {
            inbox.line(enqueue_v2(200u + i, {10 + int32_t(i), 11 + int32_t(i)}, 128u));
        }
        // Prefill all 24 slots first (at least one tick to admit from inbox and run prefill).
        do {
            check(loop.tick(), "conf B=24: prefill tick ok");
        } while (loop.scheduler().count_state(banz::dsv41::sched::SlotState::kPrefill) > 0u ||
                 loop.pending_count() > 0u);
        // Snapshot stats right before the pure 24-slot decode step!
        const uint64_t pruned_before   = spec.stats().conf_pruned_rows;
        const uint64_t promoted_before = spec.stats().conf_promoted_rows;
        check(loop.tick(), "conf B=24: decode tick 1 ok");
        uint32_t sum_draft_caps = 0u;
        for (const sv::DraftReq& r : drafter.last_reqs) sum_draft_caps += r.draft_cap;
        check(drafter.last_reqs.size() == 24u, "conf B=24: 24 draft reqs");
        check(sum_draft_caps <= 72u, "conf B=24: MtpDraft total draft_cap <= 72 (not 120!)");
        check(stepper.last_rows.size() <= 96u, "conf B=24: total verify rows <= 96 (stays inside b=96!)");
        check(stepper.last_rows.size() == 96u, "conf B=24: redistributed freed rows to fill exact b=96");
        check((spec.stats().conf_pruned_rows - pruned_before) == 24u &&
                  (spec.stats().conf_promoted_rows - promoted_before) == 24u,
              "conf B=24: 12 low slots pruned (-24 rows) and 12 high slots promoted (+24 rows)");
        // Verify next tick proactively shifts draft_cap <= 72 toward high-confidence slots!
        check(loop.tick(), "conf B=24: decode tick 2 ok");
        uint32_t sum_draft_caps_2 = 0u;
        uint32_t low_cap_sum = 0u, high_cap_sum = 0u;
        for (const sv::DraftReq& r : drafter.last_reqs) {
            sum_draft_caps_2 += r.draft_cap;
            if (r.slot < 12u) low_cap_sum += r.draft_cap;
            else high_cap_sum += r.draft_cap;
        }
        check(sum_draft_caps_2 <= 72u && high_cap_sum > low_cap_sum,
              "conf B=24 tick 2: adaptive draft_cap stays <= 72 and allocates more draft budget to high-conf slots");
    }
}

// A prompt of `n` tokens of chat `seed` that shares no beginning with branch().
std::vector<int32_t> alone(uint32_t n, int32_t seed) {
    std::vector<int32_t> ids(n);
    for (size_t i = 0u; i < ids.size(); ++i) ids[i] = (int32_t(i) * 11 + seed * 3 + 1) % 50 + 10;
    return ids;
}

// Each chat's rows as the stepper saw them (one list from each reset or resume), the first row's ladder end, the
// resume points and stale ring reads, with the ladder on or off.
struct LadderRun {
    std::vector<size_t>   rows;
    std::vector<int32_t>  first_end;
    std::vector<uint64_t> resumed;
    size_t                stale = 0u;
    std::vector<int32_t>  first_from;  // BANZ_CORE_LADDER_LAYERS: each chat's first row's ladder start
};

// `layers`: the BANZ_CORE_LADDER_LAYERS value while the loop is made (nullptr: unset); `extras` and `setup` as in
// run_prompts.
LadderRun ladder_run(const std::vector<std::vector<int32_t>>& prompts, bool on, const char* layers = nullptr,
                     const std::vector<std::string>& extras = {},
                     const std::function<void(sv::BatchLoop&)>& setup = nullptr) {
    FakeRingStepper stepper;
    if (on) stepper.ladder = banz::core::PromptLadder{40u, 21u, 8u, 5u};
    stepper.piece = 16u;
    if (layers != nullptr) ::setenv("BANZ_CORE_LADDER_LAYERS", layers, 1);
    run_prompts(stepper, prompts, extras, setup);
    ::unsetenv("BANZ_CORE_LADDER_LAYERS");
    LadderRun r;
    for (const auto& chat : stepper.ladder_ends) {
        r.rows.push_back(chat.size());
        r.first_end.push_back(chat.empty() ? -1 : chat.front().second);
    }
    r.resumed    = stepper.resumed_at;
    r.stale      = stepper.stale;
    r.first_from = stepper.ladder_froms;
    return r;
}

// BANZ_CORE_LADDER_LAYERS in the request loop (read when the loop is made; ladder as below: L 40, a 21, W 8, D 5,
// pieces of 16, truncate room 368). Value 1: a fresh 900 token prompt's rows carry the start before alignment, 380
// (end 368 as today), its floor rises from 520 to 532 = P - R, and every chat reuses, reads fresh and comes back from
// host RAM as with the switch off. Value 2 (resume rows: the larger of the drafter's 5 rows and a host page, 128):
// start 620, end 608, floor 772, so the chat sharing 600 tokens reads them fresh (the one hit this value gives up),
// the next turn goes on from the end, and the host RAM chat still comes back at 896 (its floor 872). A bad value is
// off. No stale ring row in any run.
void test_ladder_layers_in_loop() {
    const std::vector<int32_t>              first = branch(900u, 0u, 1);
    const std::vector<std::vector<int32_t>> share{first, branch(600u, 300u, 2), branch(500u, 400u, 3)};
    const LadderRun off = ladder_run(share, true), one = ladder_run(share, true, "1"), two = ladder_run(share, true, "2");
    const LadderRun bad = ladder_run(share, true, "yes");
    check(one.rows == off.rows && one.first_end == off.first_end && one.resumed == off.resumed,
          "ladder layers 1: every chat reads, reuses and resumes as with the switch off");
    check(!one.first_from.empty() && one.first_from[0] == 380 && off.first_from[0] == 0 && bad.first_from[0] == 0,
          "ladder layers 1: the rows carry the start before alignment (380); off and a bad value carry none");
    check(bad.rows == off.rows && bad.first_end == off.first_end, "ladder layers: a bad value runs as off");
    check(two.rows.size() == 3u && two.first_end[0] == 608 && two.first_from[0] == 620,
          "ladder layers 2: end 608, start 620 (resume rows 128)");
    check(two.rows.size() == 3u && two.rows[1] > off.rows[1] && two.rows[1] >= 600u,
          "ladder layers 2: the chat sharing 600 tokens (below the floor 772) reads them fresh");
    std::vector<int32_t> next = first;
    for (int32_t t = 0; t < 20; ++t) next.push_back(10 + t);
    const LadderRun turn = ladder_run({first, next}, true, "2");
    check(turn.rows.size() == 2u && turn.rows[1] < 30u, "ladder layers 2: the next turn goes on from the end");
    std::vector<int32_t> back = branch(1000u, 0u, 1);
    const std::vector<std::vector<int32_t>> moved{back, alone(400u, 1), alone(400u, 2),
                                                  [&] { auto n = back; n.insert(n.end(), {70, 71, 72, 73}); return n; }()};
    const LadderRun ram_off = ladder_run(moved, true), ram1 = ladder_run(moved, true, "1");
    const LadderRun ram2 = ladder_run(moved, true, "2");
    check(ram1.resumed == ram_off.resumed && ram2.resumed == ram_off.resumed && !ram2.resumed.empty() &&
              ram2.resumed.back() == 896u,
          "ladder layers 1 and 2: a chat moved to host RAM comes back at 896 as with the switch off");
    check(one.stale == 0u && two.stale == 0u && turn.stale == 0u && ram1.stale == 0u && ram2.stale == 0u,
          "ladder layers: no stale ring row read");
}

// The first chat cancelled in its reply, then the edit of its last message, BANZ_CORE_LADDER_LAYERS `layers`
// (nullptr: unset). A cancel clears the chat's slot (cancel_active), so the edit reads fresh in every value.
LadderRun cancel_then_edit(const std::vector<int32_t>& first, const std::vector<int32_t>& edit, const std::string& turn,
                           const char* layers) {
    FakeRingStepper stepper;
    stepper.ladder = banz::core::PromptLadder{40u, 21u, 8u, 5u};
    stepper.piece  = 16u;
    if (layers != nullptr) ::setenv("BANZ_CORE_LADDER_LAYERS", layers, 1);
    std::vector<std::string>        frames;
    sv::Wire                        wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                       inbox(wire, true, false);
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots     = FakeRingStepper::kSlots;
    cfg.max_positions = 1200u;
    sv::BatchLoop loop(stepper, wire, inbox, kVocab, cfg);
    ::unsetenv("BANZ_CORE_LADDER_LAYERS");
    const KvCopy kv = attach_core_kv(loop, stepper, cfg);
    inbox.line(enqueue_v2(1u, first, 30u, turn));
    for (int i = 0; i < 400 && !any_frame_has(frames, "\"tok\""); ++i) check(loop.tick(), "turn cancel: tick ok");
    inbox.line("{\"cmd\":\"cancel\",\"id\":1}");
    drain_loop(loop);
    check(any_frame_has(frames, "\"event\":\"cancelled\""),
          "turn cancel: the first chat is cancelled (" + std::to_string(frames.size()) + " frames, last " +
              (frames.empty() ? std::string{} : frames.back().substr(0, 120)) + ")");
    inbox.line(enqueue_v2(2u, edit, 2u, turn));
    drain_loop(loop);
    tally(kv);
    LadderRun r;
    for (const auto& chat : stepper.ladder_ends) r.rows.push_back(chat.size());
    r.resumed = stepper.resumed_at;
    r.stale   = stepper.stale;
    return r;
}

// BANZ_CORE_LADDER_LAYERS 3 in the request loop (the ladder as above, pieces of 16, truncate room 368, host page 128):
// a 900 token prompt whose last message starts at 700 keeps its page edge 640 (260 rows: above value 2's 128, within
// the room): start 488, end 480, floor 640. A second turn that edits the last message goes on from 700 (value 2 reads
// it fresh), a side request that leaves the last turn out from 640, a retry from the end, a later chat below 640 reads
// fresh (no row below the kept start has state; 636 too, above the floor 632 the ladder end 480 alone would give), a
// third turn goes on from the end, after a cancelled reply the edit
// reads fresh as with the switch off (a cancel clears the slot in every value), and a 1,000 token chat moved to host
// RAM comes back at its kept start 640 for an edited last message (value 2: fresh). Without a turn start (no field, no
// turn token in the facts) value 3 runs as value 2; the facts' turn token gives the same start as the field. No stale
// ring row in any run.
void test_ladder_turn_in_loop() {
    const std::vector<int32_t> first = branch(900u, 0u, 1), edit = branch(700u, 200u, 5), side = branch(640u, 50u, 7);
    const std::vector<int32_t> below = branch(600u, 300u, 9);
    const std::string          t700  = ",\"last_turn_start\":700";
    const LadderRun e3 = ladder_run({first, edit}, true, "3", {t700, t700}), e2 = ladder_run({first, edit}, true, "2");
    check(!e3.first_from.empty() && e3.first_from[0] == 488 && e3.first_end[0] == 480,
          "turn 3: the kept start 640 moves the ladder start to 488 (end 480)");
    check(e3.resumed == std::vector<uint64_t>{700u} && e3.rows.size() == 2u && e3.rows[1] < 220u,
          "turn 3: an edited last message goes on from 700");
    check(e2.rows.size() == 2u && e2.rows[1] >= 600u, "turn 2: the same edit reads the prompt fresh");
    const LadderRun s3 = ladder_run({first, side}, true, "3", {t700, t700});
    check(s3.resumed == std::vector<uint64_t>{640u}, "turn 3: a side request without the last turn goes on from 640");
    const LadderRun r3 = ladder_run({first, first}, true, "3", {t700, t700});
    check(!r3.rows.empty() && (r3.rows.size() == 1u || r3.rows[1] < 4u), "turn 3: a retry goes on from the end");
    const LadderRun b3 = ladder_run({first, below}, true, "3", {t700, t700});
    check(b3.resumed.empty() && b3.rows.size() == 2u && b3.rows[1] >= 600u,
          "turn 3: a chat sharing 600 (below the kept start) reads fresh");
    const LadderRun g3 = ladder_run({first, branch(636u, 264u, 11)}, true, "3", {t700, t700});
    check(g3.resumed.empty() && g3.rows.size() == 2u && g3.rows[1] >= 636u && g3.stale == 0u,
          "turn 3: a chat sharing 636 (above the end's own floor 632, below the kept start 640) reads fresh");
    std::vector<int32_t> third = edit;
    for (int32_t t = 0; t < 20; ++t) third.push_back(10 + t);
    const LadderRun t3 = ladder_run({first, edit, third}, true, "3", {t700, t700, t700});
    check(t3.resumed.size() == 2u && t3.resumed[0] == 700u && t3.resumed[1] == 900u,
          "turn 3: the third turn goes on from the end of the second");
    const LadderRun c3 = cancel_then_edit(first, edit, t700, "3"), c0 = cancel_then_edit(first, edit, t700, nullptr);
    check(c3.rows == c0.rows && c3.resumed == c0.resumed && c3.resumed.empty() && c3.rows.size() == 2u,
          "turn 3: after a cancelled reply (its slot cleared) the edit reads fresh as with the switch off");
    const std::vector<int32_t>              back = branch(1000u, 0u, 1);
    const std::vector<std::vector<int32_t>> moved{back, alone(400u, 1), alone(400u, 2), branch(760u, 60u, 4)};
    const std::string                       t760 = ",\"last_turn_start\":760";
    const LadderRun m3 = ladder_run(moved, true, "3", {t760, "", "", t760}), m2 = ladder_run(moved, true, "2");
    check(!m3.resumed.empty() && m3.resumed.back() == 640u,
          "turn 3: a chat moved to host RAM comes back at its kept start 640 for an edited last message");
    check(m2.resumed.empty() || m2.resumed.back() != 640u, "turn 2: host RAM holds no window at 640");
    const LadderRun n3 = ladder_run({first, edit}, true, "3"), two = ladder_run({first}, true, "2");
    check(!n3.first_from.empty() && n3.first_from[0] == two.first_from[0] && n3.resumed.empty(),
          "turn 3 without a turn start: value 2 (start 620, the edit reads fresh)");
    std::vector<int32_t> marked = first;
    marked[700]                 = 99;
    const auto facts = [](sv::BatchLoop& loop) {
        loop.set_model_facts(banz::core::serve::with_turn_opens(
            banz::core::serve::facts_last_token_thinking({sv::kEosId}, sv::kThinkOpen, sv::kThinkClose), {99}));
    };
    const LadderRun f3 = ladder_run({marked}, true, "3", {}, facts);
    check(!f3.first_from.empty() && f3.first_from[0] == 488, "turn 3: the facts' turn token gives the kept start");
    const LadderRun off = ladder_run({first, edit}, true, nullptr, {t700, t700}), off0 = ladder_run({first, edit}, true);
    check(off.rows == off0.rows && off.first_from == off0.first_from && off.resumed == off0.resumed,
          "turn: with the switch off the field changes nothing");
    const size_t stale = e3.stale + s3.stale + r3.stale + b3.stale + g3.stale + t3.stale + c3.stale + m3.stale;
    check(stale + n3.stale + f3.stale == 0u, "turn 3: no stale ring row read");
}

// BANZ_CORE_SOLO_PIECE in the request loop: base pieces of 16 rows, solo pieces of `solo` rows (0: off), the ladder
// L 40, a 21, W 8, D 5 with BANZ_CORE_LADDER_LAYERS=1 (a fresh 900 token prompt starts its upper layers at 380, so its
// solo pieces end at or below 368). `between(loop, inbox, tick)` runs before each tick (joins, cancels).
struct SoloRig {
    FakeRingStepper                 stepper;
    std::vector<std::string>        frames;
    sv::Wire                        wire{[this](const std::string& l) { frames.push_back(l); }};
    sv::Inbox                       inbox{wire, true, false};
    banz::dsv41::sched::SchedConfig cfg{};

    explicit SoloRig(uint32_t solo) {
        stepper.ladder            = banz::core::PromptLadder{40u, 21u, 8u, 5u};
        stepper.piece             = 16u;
        cfg.max_slots             = FakeRingStepper::kSlots;
        cfg.max_positions         = 1200u;
        cfg.solo_prefill_budget   = 16u;
        cfg.concurrent_prefill_budget = 16u;
        cfg.solo_piece_rows       = solo;
    }
};

using Between = std::function<void(sv::BatchLoop&, sv::Inbox&, int)>;

// Each prompt on its own (the loop drained between them), `between` before every tick; the active chat count before
// each step in `active` (index: the stepper's step number - 1).
void solo_drive(SoloRig& rig, const std::vector<std::vector<int32_t>>& prompts, const Between& between,
                std::vector<uint32_t>& active) {
    ::setenv("BANZ_CORE_LADDER_LAYERS", "1", 1);
    sv::BatchLoop loop(rig.stepper, rig.wire, rig.inbox, kVocab, rig.cfg);
    ::unsetenv("BANZ_CORE_LADDER_LAYERS");
    const KvCopy kv = attach_core_kv(loop, rig.stepper, rig.cfg);
    int          t  = 0;
    for (size_t i = 0u; i < prompts.size(); ++i) {
        rig.inbox.line(enqueue_v2(i + 1u, prompts[i], 2u));
        for (int k = 0; k < 400; ++k, ++t) {
            if (between) between(loop, rig.inbox, t);
            const uint32_t before = rig.stepper.steps;
            check(loop.tick(), "solo: tick ok");
            for (uint32_t s = before; s < rig.stepper.steps; ++s) active.push_back(loop.scheduler().active_count());
            if (loop.scheduler().empty() && loop.pending_count() == 0u) break;
        }
    }
    tally(kv);
}

// The rows of each piece of slot 0's first chat, in order, as text ("32,32,...").
std::string solo_rows(const FakeRingStepper& s, uint32_t first_step, uint32_t last_step, uint32_t slot) {
    std::string out;
    for (const FakeRingStepper::Piece& p : s.pieces) {
        if (p.slot != slot || p.step < first_step || p.step > last_step || p.rows < 2u) continue;
        out += (out.empty() ? "" : ",") + std::to_string(p.rows);
    }
    return out;
}

// Whether every prompt position of a chat [from, plen) ran exactly once, in order, in slot `slot`'s pieces.
bool read_once(const FakeRingStepper& s, uint32_t slot, int32_t from, int32_t plen) {
    int32_t next = from;
    for (const FakeRingStepper::Piece& p : s.pieces) {
        if (p.slot != slot || p.first >= plen || p.first + int32_t(p.rows) <= from) continue;
        if (p.first != next) return false;
        next += int32_t(p.rows);
    }
    return next >= plen;
}

void test_solo_pieces_alone() {
    const std::vector<int32_t> first = branch(900u, 0u, 1);
    std::vector<uint32_t>      act_on, act_off;
    SoloRig                    on(32u), off(0u);
    solo_drive(on, {first}, nullptr, act_on);
    solo_drive(off, {first}, nullptr, act_off);
    std::string want_on = "32,32,32,32,32,32,32,32,32,32,32", want_off;
    for (int i = 0; i < 34; ++i) want_on += ",16";
    for (int i = 0; i < 56; ++i) want_off += (want_off.empty() ? "" : ",") + std::string("16");
    check(solo_rows(on.stepper, 1u, 999u, 0u) == want_on + ",4", "solo: 11 pieces of 32 below the cut edge 368");
    check(solo_rows(off.stepper, 1u, 999u, 0u) == want_off + ",4", "solo off: today's 16 row pieces");
    check(on.stepper.ladder_ends == off.stepper.ladder_ends && on.stepper.ladder_froms == off.stepper.ladder_froms,
          "solo: every row with the same ladder end and start as off");
    check(read_once(on.stepper, 0u, 0, 900) && on.stepper.stale == 0u, "solo: every row once, no stale ring row");
    check(frames_with(on.frames, "\"event\":\"done\"") == 1u && frames_with(off.frames, "\"event\":\"done\"") == 1u,
          "solo: the chat ends as with the switch off");
}

void test_solo_pieces_join_and_cancel() {
    const std::vector<int32_t> first = branch(900u, 0u, 1);
    SoloRig                    join(32u);
    std::vector<uint32_t>      act;
    solo_drive(join, {first}, [](sv::BatchLoop&, sv::Inbox& in, int t) {
        if (t == 3) in.line(enqueue_v2(7u, alone(100u, 7), 2u));
    }, act);
    bool two_base = true, had_two = false;
    for (const FakeRingStepper::Piece& p : join.stepper.pieces) {
        if (p.step - 1u >= act.size() || act[p.step - 1u] < 2u) continue;
        had_two  = true;
        two_base = two_base && p.rows <= 16u;
    }
    check(had_two && two_base, "solo: while a second chat reads or writes, pieces of 16 at most");
    check(read_once(join.stepper, 0u, 0, 900) && read_once(join.stepper, 1u, 0, 100) && join.stepper.stale == 0u,
          "solo: a chat joining in the middle; both read every row once, no stale ring row");

    SoloRig cancel(32u);
    act.clear();
    solo_drive(cancel, {first}, [](sv::BatchLoop&, sv::Inbox& in, int t) {
        if (t == 3) in.line(enqueue_v2(7u, alone(300u, 7), 2u));
        if (t == 4) in.line("{\"cmd\":\"cancel\",\"req_id\":7,\"id\":7}");
    }, act);
    bool solo_after = false;
    for (const FakeRingStepper::Piece& p : cancel.stepper.pieces) solo_after |= p.step > 5u && p.rows == 32u;
    check(solo_after && read_once(cancel.stepper, 0u, 0, 900), "solo: the joined chat cancelled, solo pieces again");
    check(any_frame_has(cancel.frames, "\"req_id\":7", "cancelled"), "solo: the joined chat ends cancelled");
}

void test_solo_pieces_reuse_and_host_ram() {
    const std::vector<int32_t>              first = branch(900u, 0u, 1);
    const std::vector<std::vector<int32_t>> share{first, branch(600u, 300u, 2), branch(500u, 400u, 3)};
    SoloRig                                 on(32u), off(0u);
    std::vector<uint32_t>                   act;
    solo_drive(on, share, nullptr, act);
    solo_drive(off, share, nullptr, act);
    check(on.stepper.resumed_at == off.stepper.resumed_at && on.stepper.stale == 0u,
          "solo: shared beginnings reused as with the switch off, no stale ring row");
    bool from_600 = false;
    for (const FakeRingStepper::Piece& p : on.stepper.pieces) from_600 |= p.first == 600 && p.rows == 32u;
    check(from_600, "solo: a chat going on from 600 (no ladder) reads solo pieces from there");
    std::vector<int32_t>                    back = branch(1000u, 0u, 1);
    std::vector<int32_t>                    again = back;
    again.insert(again.end(), {70, 71, 72, 73});
    const std::vector<std::vector<int32_t>> moved{back, alone(400u, 1), alone(400u, 2), again};
    SoloRig                                 ram_on(32u), ram_off(0u);
    solo_drive(ram_on, moved, nullptr, act);
    solo_drive(ram_off, moved, nullptr, act);
    check(ram_on.stepper.resumed_at == ram_off.stepper.resumed_at && !ram_on.stepper.resumed_at.empty() &&
              ram_on.stepper.stale == 0u,
          "solo: a chat moved to host RAM comes back where it does with the switch off");
    check(frames_with(ram_on.frames, "\"event\":\"done\"") == 4u && frames_with(on.frames, "\"event\":\"done\"") == 3u,
          "solo: every reused and returning chat ends");
}

// 24 chats arriving together, each with its own slot: every chat reads every row once and ends; no step with two or
// more chats at work holds a solo piece.
class FakePieceStepper final : public sv::BatchStepper {
public:
    std::vector<std::vector<int32_t>> fed;  // a slot's positions in step order
    std::vector<uint32_t>             big;  // the step numbers with a run of more than 16 rows
    uint32_t                          steps = 0u;

    bool reset_slot(uint32_t slot, std::string&) override {
        if (slot >= fed.size()) fed.resize(slot + 1u);
        fed[slot].clear();
        return true;
    }
    uint64_t free_hbm_bytes() const override { return 48ull << 30; }
    bool step_batch(const std::vector<sv::BatchRow>& rows, uint32_t, bool, std::vector<std::vector<float>>& logits_out,
                    std::string&) override {
        ++steps;
        logits_out.assign(rows.size(), {});
        size_t run = 0u;
        for (size_t i = 0u; i < rows.size(); ++i) {
            run = (i > 0u && rows[i - 1u].slot_id == rows[i].slot_id) ? run + 1u : 1u;
            if (run == 17u) big.push_back(steps);
            if (rows[i].slot_id >= fed.size()) fed.resize(rows[i].slot_id + 1u);
            fed[rows[i].slot_id].push_back(rows[i].position);
            if (!rows[i].want_logits) continue;
            logits_out[i].assign(kVocab, 0.0f);
            logits_out[i][size_t(rows[i].token + 1) % kVocab] = 10.0f;
        }
        return true;
    }
};

void test_solo_pieces_24_chats() {
    std::vector<std::string>        frames;
    sv::Wire                        wire([&](const std::string& l) { frames.push_back(l); });
    sv::Inbox                       inbox(wire, true, false);
    FakePieceStepper                stepper;
    banz::dsv41::sched::SchedConfig cfg{};
    cfg.max_slots                 = 24u;
    cfg.max_positions             = 1024u;
    cfg.solo_prefill_budget       = 16u;
    cfg.concurrent_prefill_budget = 16u;
    cfg.solo_piece_rows           = 32u;
    sv::BatchLoop loop(stepper, wire, inbox, kVocab, cfg);
    for (uint32_t c = 0u; c < 24u; ++c) inbox.line(enqueue_v2(c + 1u, alone(100u + 7u * c, int32_t(c)), 3u));
    std::vector<uint32_t> active;
    for (int k = 0; k < 2000 && !(loop.scheduler().empty() && loop.pending_count() == 0u && k > 0); ++k) {
        const uint32_t before = stepper.steps;
        check(loop.tick(), "solo 24: tick ok");
        for (uint32_t s = before; s < stepper.steps; ++s) active.push_back(loop.scheduler().active_count());
    }
    bool crowd_base = true;
    for (uint32_t s : stepper.big) crowd_base = crowd_base && s - 1u < active.size() && active[s - 1u] <= 1u;
    check(crowd_base, "solo 24: no solo piece while two or more chats are at work");
    check(frames_with(frames, "\"event\":\"done\"") == 24u, "solo 24: every chat ends");
    bool once = stepper.fed.size() == 24u;
    for (uint32_t c = 0u; once && c < 24u; ++c) {
        for (uint32_t p = 0u; p < 100u + 7u * c; ++p) once = once && p < stepper.fed[c].size() && stepper.fed[c][p] == int32_t(p);
    }
    check(once, "solo 24: every chat reads every prompt row once, in order");
}

// BANZ_PROMPT_LADDER in the request loop (the stepper's ladder L 40, a 21, W 8, D 5, pieces of 16 rows; the loop adds
// the stepper's truncate room, 368 rows, as the ladder's resume rows: tail 520, so a 900 token prompt's end is 368 and
// its floor 520). No chat reads more rows than with the ladder off:
// - a later chat sharing 600 tokens (above the floor, within the room of the first chat's 902 rows) reuses them;
// - one sharing 500 (below the floor and past the room: the ladder off reads it whole too) starts fresh with a ladder;
// - the next turn goes on from the end and runs no ladder;
// - a 1,000 token chat moved to host RAM by two others comes back at its prompt's last full page (896; its floor 632).
void test_ladder_never_behind_live() {
    const std::vector<int32_t>              first = branch(900u, 0u, 1);
    const std::vector<std::vector<int32_t>> share{first, branch(600u, 300u, 2), branch(500u, 400u, 3)};
    const LadderRun                         on = ladder_run(share, true), off = ladder_run(share, false);
    check(on.rows.size() == 3u && off.rows.size() == 3u, "ladder: three chats stepped");
    if (on.rows.size() != 3u || off.rows.size() != 3u) return;
    check(on.first_end[0] == 368 && off.first_end[0] == 0, "ladder: a fresh 900 token prompt runs its ladder to 368");
    check(on.rows[1] == off.rows[1] && on.rows[1] < 320u,
          "ladder: a chat sharing 600 tokens (above the floor 520) reuses them as with the ladder off (" +
              std::to_string(on.rows[1]) + " rows, off " + std::to_string(off.rows[1]) + ")");
    check(on.rows[2] == off.rows[2] && on.first_end[2] > 0,
          "ladder: a chat sharing 500 (below the floor, past the room) reads it whole as with the ladder off, with a ladder");
    std::vector<int32_t> next = first;
    for (int32_t t = 0; t < 20; ++t) next.push_back(10 + t);
    const LadderRun turn = ladder_run({first, next}, true);
    check(turn.rows.size() == 2u && turn.rows[1] < 30u && turn.first_end[1] == 0,
          "ladder: the next turn goes on from the end and runs no ladder");
    std::vector<int32_t> back = branch(1000u, 0u, 1);
    const std::vector<std::vector<int32_t>> moved{back, alone(400u, 1), alone(400u, 2),
                                                  [&] { auto n = back; n.insert(n.end(), {70, 71, 72, 73}); return n; }()};
    const LadderRun ram = ladder_run(moved, true), ram_off = ladder_run(moved, false);
    check(ram.resumed == ram_off.resumed && !ram.resumed.empty() && ram.resumed.back() == 896u,
          "ladder: a chat moved to host RAM comes back at 896 as with the ladder off");
    check(on.stale == 0u && turn.stale == 0u && ram.stale == 0u, "ladder: no stale ring row read");
}

} // namespace

int main() {
    ::setenv("BANZ_DSV41_PREFIX_REUSE", "1", 1);  // read once, by the first match of a prompt over 64 tokens
    ::setenv("BANZ_PROMPT_LADDER", "1", 1);  // read once; only a stepper that gives a ladder runs one
    test_greedy_length();
    test_eos_and_cancel();
    test_bounds_and_failure();
    test_thinking_and_sampling();
    test_inbox();
    test_inbox_fresh_seed();
    test_radix_checkpoints_pin_reuse_evict_lru();
    test_steer_field_reaches_every_row();
    test_host_tier_brings_a_chat_back();
    test_a_second_cut_reads_no_row_of_the_longer_chat();
    test_a_cut_below_a_restored_window_reads_no_unknown_row();
    test_serve_tree_branch_a_and_b_and_conf_gate();
    test_ladder_never_behind_live();
    test_ladder_layers_in_loop();
    test_ladder_turn_in_loop();
    test_solo_pieces_alone();
    test_solo_pieces_join_and_cancel();
    test_solo_pieces_reuse_and_host_ram();
    test_solo_pieces_24_chats();
    for (uint32_t chats : {1u, 2u, 4u, 8u, 12u, 16u, 24u}) test_refused_step_fails_only_its_chats(chats);
    test_stood_rerun_only_counts();
    for (uint32_t chats : {1u, 2u, 4u, 8u, 12u, 16u, 24u}) test_non_finite_draw_ends_only_its_chat(chats);
    check(g_kv_events == 0u, "core KV copy off: no row event reaches it");
    g_core_kv = true;  // the same loops again, each row event compared with the core pool's copy
    test_host_tier_brings_a_chat_back();
    test_a_second_cut_reads_no_row_of_the_longer_chat();
    test_a_cut_below_a_restored_window_reads_no_unknown_row();
    test_serve_tree_branch_a_and_b_and_conf_gate();
    check(g_kv_events > 0u, "core KV copy on: " + std::to_string(g_kv_events) + " row events compared");
    std::printf("test_banz_dsv41_serve: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
