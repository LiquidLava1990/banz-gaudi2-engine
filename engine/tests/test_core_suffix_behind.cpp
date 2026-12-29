// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_SUFFIX_BEHIND: the suffix drafts' index of a prompt is filled by a host thread while the next launch runs
// (banz/core/jobs_behind.hpp, SpecDecoder::observe_chat). Every row the stepper is given (slot, position, token: the
// prompt, every anchor, every draft) and every frame must be the same as with the index filled on the loop's thread,
// word by word: 1, 2 and 16 chats, prompts of 100 to 39,723 tokens, a shared and a per chat index, a second question on
// a kept chat, a cancel in the middle. No card, no model.
#include "banz/core/jobs_behind.hpp"
#include "banz/core/serve/batch_loop.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace cs = banz::core::serve;
namespace cd = banz::core::drafts;

constexpr size_t   kVocab = 256u;
constexpr uint32_t kSlots = 16u, kPiece = 2048u;

int g_checks = 0, g_fails = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_fails;
    std::printf("FAIL %s\n", what.c_str());
}

int32_t next_word(int32_t t) { return 10 + (t - 10 + 7) % 50; }

// Greedy target: next_word, but another word after each position of the form 61 k (so drafts are also refused).
class Target final : public cs::BatchStepper {
public:
    std::vector<int64_t> rows;  // every row given: slot, position, token
    bool     reset_slot(uint32_t, std::string&) override { return true; }
    bool     resume_slot(uint32_t, std::span<const int32_t>, uint64_t, bool, std::string&) override { return true; }
    bool     rollback_slot(uint32_t, std::span<const int32_t>, uint64_t, std::string&) override { return true; }
    uint32_t max_verify_depth() const override { return 7u; }
    uint32_t max_prefix_truncate_room() const override { return 2031u; }
    uint64_t free_hbm_bytes() const override { return 1ull << 30; }
    bool step_batch(const std::vector<cs::BatchRow>& in, uint32_t, bool, std::vector<std::vector<float>>& out,
                    std::string&) override {
        out.assign(in.size(), {});
        rows.push_back(-int64_t(in.size()));
        for (size_t i = 0u; i < in.size(); ++i) {
            rows.push_back((int64_t(in[i].slot_id) << 52) | (int64_t(in[i].position) << 20) | int64_t(in[i].token));
            if (!in[i].want_logits) continue;
            const int32_t w = in[i].position % 61 == 0 ? 60 + in[i].position % 13 : next_word(in[i].token);
            out[i].assign(kVocab, 0.0f);
            out[i][size_t(w)] = 1.0f;
        }
        return true;
    }
};

// A model drafter that is always wrong, so a kept draft came from the index.
class WrongDrafts final : public cs::DraftSource {
public:
    bool draft(uint32_t, int32_t, int32_t, uint32_t depth, std::vector<int32_t>& out, std::string&) override {
        out.assign(depth, 200);
        return true;
    }
    bool commit(uint32_t, int32_t, uint32_t, std::string&) override { return true; }
};

std::vector<int32_t> prompt(uint32_t len, int32_t seed) {
    std::vector<int32_t> ids(len);
    int32_t              t = 10 + seed % 50;
    for (uint32_t i = 0u; i < len; ++i) {
        ids[i] = t;
        t      = i % 83u == 82u ? 10 + int32_t((i * 13u + uint32_t(seed)) % 50u) : next_word(t < 60 ? t : 10);
    }
    return ids;
}

std::string enqueue(uint64_t id, const std::vector<int32_t>& ids, uint32_t tokens) {
    std::string s;
    for (const int32_t t : ids) s += (s.empty() ? "" : ",") + std::to_string(t);
    return "{\"cmd\":\"enqueue\",\"req_id\":" + std::to_string(id) + ",\"prompt_ids\":[" + s + "],\"max_tokens\":" +
           std::to_string(tokens) + ",\"temperature\":0.0,\"top_k\":0,\"top_p\":1.0,\"min_p\":0.0,\"stop\":[]," +
           "\"cached_prefix_tokens\":0,\"prefix_block_hashes\":[],\"levers\":{}}";
}

// A frame without its measured times: every number after a key that names seconds, milliseconds or a rate.
std::string untimed(const std::string& l) {
    static const std::regex kTimes("(\"[a-z_]*(_ms|_s|_us|_tps|per_second)\":)[-0-9.e+]+");
    return std::regex_replace(l, kTimes, "$1T");
}

struct Rig {
    Target                         step;
    WrongDrafts                    drafts;
    std::vector<std::string>       frames;  // everything sent, in order, but the progress frames (paced by the clock)
    cs::Wire                       wire{[this](const std::string& l) {
        if (l.find("\"event\":\"progress\"") == std::string::npos) frames.push_back(untimed(l));
    }};
    cs::Inbox                      inbox{wire, true, false};
    std::unique_ptr<cs::SpecDecoder> spec;
    std::unique_ptr<cs::BatchLoop> loop;

    Rig(bool behind, bool per_chat) {
        cs::SpecSwitches sw;
        sw.suffix_per_chat        = per_chat;
        sw.suffix_cfg.child_index = true;
        sw.suffix_cfg.max_match   = 8u;  // room for guesses after a long match (suffix_draft.hpp)
        sw.suffix_behind          = behind;
        cd::DraftPolicy p;
        p.mode        = cd::DraftMode::Fixed;
        p.fixed_nextn = 5u;
        spec          = std::make_unique<cs::SpecDecoder>(step, drafts, p, sw);
        cs::sched::SchedConfig cfg{};
        cfg.max_slots                        = kSlots;
        cfg.max_positions                    = 65536u;
        cfg.solo_prefill_budget              = kPiece;
        cfg.concurrent_prefill_budget        = kPiece;
        cfg.shortest_remaining_prefill_first = true;
        loop = std::make_unique<cs::BatchLoop>(step, wire, inbox, kVocab, cfg);
        loop->set_prefix_reuse(true);
        loop->set_max_batch_rows(kPiece);
        loop->set_speculation(spec.get());
    }
    void drain() {
        for (int i = 0; i < 20000; ++i) {
            if (!loop->tick()) return check(false, "tick ok");
            if (loop->scheduler().empty() && loop->pending_count() == 0u) return;
        }
        check(false, "the loop drains");
    }
};

// What `drive` makes a loop do, with the index on the loop's thread and behind it: the same rows, words and drafts.
template <class Drive>
void same(const std::string& what, bool wants_hits, bool wants_behind, Drive&& drive) {
    for (const bool per_chat : {true, false}) {
        Rig off(false, per_chat), on(true, per_chat);
        drive(off);
        drive(on);
        const std::string at = what + (per_chat ? ", an index a chat" : ", one index");
        check(on.step.rows == off.step.rows, at + ": every row the same");
        check(on.frames == off.frames && !on.frames.empty(), at + ": every word and frame the same");
        for (size_t i = 0u; i < std::min(on.frames.size(), off.frames.size()); ++i) {
            if (on.frames[i] == off.frames[i]) continue;
            std::printf("  off %s\n  on  %s\n", off.frames[i].substr(0u, 600u).c_str(), on.frames[i].substr(0u, 600u).c_str());
            break;
        }
        const cs::SpecStats &a = off.spec->stats(), &b = on.spec->stats();
        check(a.suffix_hits == b.suffix_hits && a.suffix_drafted == b.suffix_drafted &&
                  a.suffix_accepted == b.suffix_accepted && a.accepted == b.accepted,
              at + ": the same drafts and accepts");
        check(!wants_hits || b.suffix_accepted > 0u, at + ": the index drafted and was right");
        check(off.spec->indexed_behind() == 0u, at + ": nothing behind with the switch off");
        check((on.spec->indexed_behind() > 0u) == wants_behind, at + ": the prompt's pieces went behind");
    }
}

void test_prompts() {
    for (const uint32_t chats : {1u, 2u, 16u}) {
        for (const uint32_t len : {20u, 100u, 2047u, 2048u, 2049u, 13975u, 39723u}) {
            if (chats == 16u && len > 20000u) continue;
            same(std::to_string(chats) + " chats of " + std::to_string(len), len > 1000u, len >= 100u, [&](Rig& r) {
                for (uint32_t c = 0u; c < chats; ++c) r.inbox.line(enqueue(c + 1u, prompt(len, int32_t(c)), 40u));
                r.drain();
            });
        }
    }
}

void test_kept_chat_and_cancel() {
    same("a second question", true, true, [](Rig& r) {
        std::vector<int32_t> ids = prompt(6000u, 1);
        r.inbox.line(enqueue(1u, ids, 20u));
        r.drain();
        const std::vector<int32_t> more = prompt(700u, 5);
        ids.insert(ids.end(), more.begin(), more.end());
        r.inbox.line(enqueue(2u, ids, 40u));
        r.drain();
    });
    same("a cancel in the middle", true, true, [](Rig& r) {
        r.inbox.line(enqueue(1u, prompt(13975u, 1), 40u));
        r.inbox.line(enqueue(2u, prompt(9000u, 2), 40u));
        for (int i = 0; i < 6; ++i) check(r.loop->tick(), "tick ok");
        r.inbox.line("{\"cmd\":\"cancel\",\"id\":1}");
        r.drain();
        r.inbox.line(enqueue(3u, prompt(13975u, 1), 40u));
        r.drain();
    });
}

// Both forms in turns in one loop (BANZ_CORE_AB), a side moved every third tick: the rows and words of either alone.
void test_turns() {
    std::string why;
    Rig         off(false, true);
    check(cs::g_suffix_behind_turns.open("0", "1", why), "the switch may take turns: " + why);
    Rig on(false, true);
    const auto drive = [](Rig& r, bool turns) {
        for (uint32_t c = 0u; c < 3u; ++c) r.inbox.line(enqueue(c + 1u, prompt(13975u - 900u * c, int32_t(c)), 40u));
        for (uint32_t i = 0u; i < 60u; ++i) {
            if (turns) cs::g_suffix_behind_turns.turn((i / 3u) % 2u);
            check(r.loop->tick(), "tick ok");
        }
        r.drain();
    };
    drive(on, true);
    cs::g_suffix_behind_turns.close();
    drive(off, false);
    check(on.step.rows == off.step.rows && on.frames == off.frames, "in turns: every row and word the same");
    check(on.spec->indexed_behind() > 0u && off.spec->indexed_behind() == 0u, "in turns: some pieces went behind");
}

// The thread itself: jobs in their order, join waits for a slow one, a job's error comes out at the join.
void test_jobs() {
    std::vector<int>  order;
    std::atomic<bool> open{false};
    {
        banz::core::JobsBehind jobs;
        check(jobs.idle(), "idle at the start");
        jobs.post([&] {
            while (!open.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            order.push_back(0);
        });
        for (int i = 1; i < 50; ++i) jobs.post([&order, i] { order.push_back(i); });
        check(!jobs.idle(), "not idle while a job waits");
        open.store(true);
        jobs.join();
        bool right = order.size() == 50u;
        for (int i = 0; right && i < 50; ++i) right = order[size_t(i)] == i;
        check(right && jobs.idle(), "join: every job ran, in order");
        jobs.post([] { throw std::runtime_error("no room"); });
        bool thrown = false;
        try {
            jobs.join();
        } catch (const std::runtime_error&) {
            thrown = true;
        }
        check(thrown && jobs.idle(), "a job's error comes out at the join, once");
        for (int i = 0; i < 20; ++i) jobs.post([&order] { order.push_back(7); });
    }
    check(order.size() == 70u, "the end runs what was handed over");
}

// The switch text, and what one 39,723 token prompt's index costs on this host.
void test_switch_and_cost() {
    for (const char* v : {"0", "", "on", "2"}) {
        ::setenv("BANZ_CORE_SUFFIX_BEHIND", v, 1);
        check(!banz::spec::suffix_behind_from_env(), std::string("'") + v + "': off");
    }
    ::setenv("BANZ_CORE_SUFFIX_BEHIND", "1", 1);
    check(banz::spec::suffix_behind_from_env(), "'1': on");
    ::unsetenv("BANZ_CORE_SUFFIX_BEHIND");
    check(!banz::spec::suffix_behind_from_env(), "unset: off");
    std::vector<int32_t> ids(39723u);
    uint64_t             x = 88172645463325252ull;
    for (int32_t& t : ids) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        t = int32_t(x % 6000u);
    }
    banz::spec::SuffixConfig cfg;
    cfg.child_index = true;
    banz::spec::SuffixDrafter d(cfg);
    const auto                t0 = std::chrono::steady_clock::now();
    for (size_t at = 0u; at < ids.size(); at += kPiece) {
        d.observe(1u, std::span<const int32_t>(ids).subspan(at, std::min<size_t>(kPiece, ids.size() - at)));
    }
    const std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - t0;
    std::printf("index of 39,723 random words: %.1f ms on this host, %zu nodes\n", ms.count(), d.node_count());
}

}  // namespace

int main() {
    test_jobs();
    test_switch_and_cost();
    test_prompts();
    test_kept_chat_and_cancel();
    test_turns();
    std::printf("test_core_suffix_behind: %d checks, %d failures\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
