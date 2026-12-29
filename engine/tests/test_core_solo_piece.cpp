// SPDX-License-Identifier: Apache-2.0
// BANZ_CORE_SOLO_PIECE (banz/core/serve/solo_piece.hpp, the serve scheduler banz/core/serve/batch_sched.hpp): a lone
// reader that no other chat waits on reads full pieces of the switch's rows, never past its ladder's cut edge, a
// prefix stop or its prompt; any writer, a writer waiting on its end, a second reader, a write step, a smaller launch
// or a smaller piece hint gives today's pieces. Host only, no model, the same for every card count.
#include "banz/core/serve/batch_sched.hpp"
#include "banz/core/serve/solo_piece.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

namespace sc = banz::core::serve::sched;
namespace sp = banz::core::serve::solo_piece;
namespace rw = banz::core::rw;

int g_pass = 0;
int g_fail = 0;

void check(bool ok, const std::string& what) {
    if (ok) {
        ++g_pass;
        return;
    }
    ++g_fail;
    std::printf("FAIL %s\n", what.c_str());
}

constexpr uint32_t kBase = 2048u;
constexpr uint32_t kSolo = 4096u;

sc::SchedConfig config(uint32_t solo, uint32_t slots = 24u) {
    sc::SchedConfig c{};
    c.max_slots                 = slots;
    c.max_positions             = 1u << 20;
    c.solo_prefill_budget       = kBase;
    c.concurrent_prefill_budget = kBase;
    c.solo_piece_rows           = solo;
    return c;
}

uint32_t admit(sc::BatchScheduler& s, uint64_t id, uint32_t plen, uint32_t resume = 0u, uint32_t hint = 0u) {
    uint32_t sid = 0u;
    const sc::AdmitStatus st = s.admit(id, plen, 64u, hint, -1, &sid, resume);
    check(st == sc::AdmitStatus::kOk, "admit " + std::to_string(id));
    return sid;
}

// The piece rows of every step until the slot's prompt is read (each plan's single piece committed).
std::vector<uint32_t> read_all(sc::BatchScheduler& s, uint32_t sid, uint32_t launch = 0u) {
    std::vector<uint32_t> rows;
    for (int guard = 0; guard < 1000 && s.slot(sid).state == sc::SlotState::kPrefill; ++guard) {
        const sc::StepPlan p = s.plan_step(0u, launch);
        if (p.prefills.size() != 1u) break;
        rows.push_back(p.prefills[0].chunk_len);
        s.commit_prefill(sid, p.prefills[0].chunk_len);
    }
    return rows;
}

std::string text(const std::vector<uint32_t>& v) {
    std::string out;
    for (uint32_t x : v) out += (out.empty() ? "" : ",") + std::to_string(x);
    return out;
}

void test_off_by_default() {
    check(sc::SchedConfig{}.solo_piece_rows == 0u, "default config: solo pieces off");
    sc::BatchScheduler s(config(0u));
    const uint32_t     sid = admit(s, 1u, 10000u);
    check(text(read_all(s, sid)) == "2048,2048,2048,2048,1808", "off: today's 2,048 row pieces");
}

void test_lone_reader_full_pieces() {
    sc::BatchScheduler s(config(kSolo));
    const uint32_t     sid = admit(s, 1u, 13975u);
    check(text(read_all(s, sid)) == "4096,4096,4096,1687", "lone reader: full 4,096 row pieces, rest today's");
    sc::BatchScheduler t(config(kSolo));
    const uint32_t     tid = admit(t, 2u, 3000u);
    check(text(read_all(t, tid)) == "2048,952", "under one solo piece left: today's pieces, never padded");
}

void test_ladder_edge() {
    sc::BatchScheduler s(config(kSolo));
    const uint32_t     sid = admit(s, 1u, 13975u);
    s.set_solo_until(sid, 8192u);
    check(text(read_all(s, sid)) == "4096,4096,2048,2048,1687", "cut edge 8,192: solo pieces below it only");
    sc::BatchScheduler t(config(kSolo));
    const uint32_t     tid = admit(t, 2u, 13975u);
    t.set_solo_until(tid, 6144u);
    check(text(read_all(t, tid)) == "4096,2048,2048,2048,2048,1687", "cut edge 6,144: the piece past it is 2,048");
    sc::BatchScheduler u(config(kSolo));
    const uint32_t     uid = admit(u, 3u, 13975u);
    u.set_solo_until(uid, 0u);
    check(text(read_all(u, uid)) == "2048,2048,2048,2048,2048,2048,1687", "cut edge 0: no solo piece");
}

void test_writer_gives_base() {
    sc::BatchScheduler s(config(kSolo));
    const uint32_t     w = admit(s, 1u, 10u);
    s.commit_prefill(w, 10u);  // the writer
    const uint32_t     r = admit(s, 2u, 20000u);
    sc::StepPlan       p = s.plan_step();
    check(p.prefills.size() == 1u && p.prefills[0].slot_id == r && p.prefills[0].chunk_len == kBase,
          "a writer beside the reader: 2,048 rows");
    p = s.plan_step(0u, 0u, rw::StepKind::kRead);
    check(p.prefills.size() == 1u && p.prefills[0].chunk_len == kBase,
          "a read step while a writer sits out: 2,048 rows");
    p = s.plan_step(0u, 0u, rw::StepKind::kWrite);
    check(p.prefills.empty(), "a write step: no piece");
    s.record_token(w, true);  // its end token: the writer waits to be released
    p = s.plan_step();
    check(p.prefills.size() == 1u && p.prefills[0].chunk_len == kBase, "a writer waiting on its end: 2,048 rows");
    s.release(w);
    p = s.plan_step();
    check(p.prefills.size() == 1u && p.prefills[0].chunk_len == kSolo, "writer gone: the solo piece again");
}

void test_second_reader_gives_base() {
    sc::BatchScheduler s(config(kSolo));
    const uint32_t     a = admit(s, 1u, 40000u);
    sc::StepPlan       p = s.plan_step();
    check(p.prefills.size() == 1u && p.prefills[0].chunk_len == kSolo, "alone: solo piece");
    s.commit_prefill(a, kSolo);
    const uint32_t b = admit(s, 2u, 9000u);  // joins in the middle
    p = s.plan_step();
    bool all_base = !p.prefills.empty();
    for (const sc::ScheduledPrefill& f : p.prefills) all_base = all_base && f.chunk_len <= kBase;
    check(all_base, "a reader joins: back to 2,048 rows at once");
    s.cancel(2u);
    p = s.plan_step();
    check(p.prefills.size() == 1u && p.prefills[0].slot_id == a && p.prefills[0].chunk_len == kSolo,
          "the joined reader cancelled: the solo piece again");
    s.release(b);
}

void test_limits() {
    sc::BatchScheduler s(config(kSolo));
    const uint32_t     sid = admit(s, 1u, 20000u);
    s.set_piece_stop(sid, 5000u);
    check(text(read_all(s, sid)).rfind("4096,904,", 0) == 0u, "a prefix stop: the solo piece ends at or before it");
    sc::BatchScheduler t(config(kSolo));
    const uint32_t     tid = admit(t, 2u, 20000u);
    check(text(read_all(t, tid, kBase)).rfind("2048,2048,", 0) == 0u, "launch rows under the solo piece: 2,048");
    sc::BatchScheduler u(config(kSolo));
    const uint32_t     uid = admit(u, 3u, 20000u, 0u, 1024u);
    check(text(read_all(u, uid)).rfind("1024,1024,", 0) == 0u, "a smaller piece hint wins");
    sc::BatchScheduler v(config(kSolo));
    const uint32_t     vid = admit(v, 4u, 9000u, 1000u);
    check(text(read_all(v, vid)) == "4096,2048,1856", "a resumed chat: solo pieces from its resume point");
}

void test_normalize() {
    sc::BatchScheduler s(config(kBase));
    check(s.config().solo_piece_rows == 0u, "solo rows not above the solo budget: off");
    sc::BatchScheduler t(config(kSolo));
    check(t.config().solo_piece_rows == kSolo, "solo rows above the budget kept");
}

void test_solo_piece_at() {
    sc::BatchScheduler s(config(kSolo));
    const uint32_t     sid = admit(s, 1u, 13975u);
    s.set_solo_until(sid, 8192u);
    check(s.solo_piece_at(sid, 0u) == kSolo && s.solo_piece_at(sid, 4096u) == kSolo, "solo piece at 0 and 4,096");
    check(s.solo_piece_at(sid, 6144u) == 0u && s.solo_piece_at(sid, 8192u) == 0u, "none past the edge");
    sc::BatchScheduler off(config(0u));
    const uint32_t     oid = admit(off, 1u, 13975u);
    check(off.solo_piece_at(oid, 0u) == 0u, "off: never a solo piece");
}

void test_many_chats() {
    sc::BatchScheduler s(config(kSolo));
    std::vector<uint32_t> sids;
    for (uint64_t id = 1u; id <= 24u; ++id) sids.push_back(admit(s, id, 14000u));
    for (int step = 0; step < 400 && s.count_state(sc::SlotState::kPrefill) > 1u; ++step) {
        const sc::StepPlan p = s.plan_step();
        for (const sc::ScheduledPrefill& f : p.prefills) {
            check(f.chunk_len <= kBase, "24 readers: no solo piece");
            s.commit_prefill(f.slot_id, f.chunk_len);
        }
        for (const sc::ScheduledDecode& d : p.decodes) s.commit_decode(d.slot_id);
    }
    check(s.count_state(sc::SlotState::kPrefill) <= 1u, "24 readers all but one read");
    const sc::StepPlan p = s.plan_step();
    for (const sc::ScheduledPrefill& f : p.prefills) check(f.chunk_len <= kBase, "23 writers and a reader: 2,048");
}

void test_switch_values() {
    uint32_t    rows = 7u;
    std::string err;
    check(sp::rows_of(nullptr, rows, err) && rows == 0u && err.empty(), "unset: off");
    check(sp::rows_of("", rows, err) && rows == 0u, "empty: off");
    check(sp::rows_of("0", rows, err) && rows == 0u, "0: off");
    check(sp::rows_of("4096", rows, err) && rows == 4096u, "4096: 4,096 rows");
    check(sp::rows_of("8192", rows, err) && rows == 8192u, "8192: a number, not a model's case");
    for (const char* bad : {"abc", "-1", "1", "4096x", "99999999999"}) {
        err.clear();
        check(!sp::rows_of(bad, rows, err) && err.find(sp::kEnvSwitch) != std::string::npos,
              std::string("refused, naming the switch: ") + bad);
    }
}

void test_until_of() {
    check(sp::until_of(0u, kBase) == sc::kSoloPieceAnywhere, "no ladder: anywhere");
    check(sp::until_of(9512u, kBase) == 8192u, "the ladder's start aligned down to the base piece");
    check(sp::until_of(8192u, kBase) == 8192u, "an aligned start kept");
    check(sp::until_of(1000u, kBase) == 0u, "a start below one base piece: none");
    check(sp::until_of(9512u, 0u) == 9512u, "no base piece known: the start itself");
}

}  // namespace

int main() {
    test_off_by_default();
    test_lone_reader_full_pieces();
    test_ladder_edge();
    test_writer_gives_base();
    test_second_reader_gives_base();
    test_limits();
    test_normalize();
    test_solo_piece_at();
    test_many_chats();
    test_switch_values();
    test_until_of();
    std::printf("%s: %d passed, %d failed\n", g_fail == 0 ? "PASS" : "FAIL", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
