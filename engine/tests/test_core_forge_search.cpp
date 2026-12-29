// SPDX-License-Identifier: Apache-2.0
// CTest core_forge_search: the foundry's search (core/player/forge_search.hpp) over a made up clock: changes that help only together are
// found, wrong ones are thrown out, the table outlives a start, and a stack that hung is never tried again.
#include "banz/core/player/forge_search.hpp"

#include <cstdio>
#include <functional>

namespace {

namespace pl = banz::core::player;

int g_bad = 0;
void check(bool ok, const std::string& what) {
    if (!ok) ++g_bad, std::printf("[FAIL] %s\n", what.c_str());
}

pl::Facts facts() {
    pl::Facts f;
    f.rows = 12u, f.sram_mib = 48u, f.first_kernel = "norm";
    f.builds  = {{"rope", "q4"}};
    f.buffers = {"q", "v", "attn_o"};
    f.works   = {{"norm/w", 40u, false, true}, {"matrix/up", 40u, true, false}, {"rope/q", 40u, false, false}};
    return f;
}

bool has(const pl::Form& f, const std::string& c) { return f.count(c) != 0u; }

// Alone "order tight" loses and "room 2" gives nothing; together they win, and more with waits by memory.
pl::Tried clock_of(const std::string& step, const pl::Form& f) {
    pl::Tried t;
    t.step = step, t.form = pl::form_text(f), t.base_ms = 100.0, t.state = "equal";
    const bool room = has(f, "room 2") || has(f, "room 3"), ruled = has(f, "order tight") || has(f, "order path");
    t.saved = room && ruled ? 3.0 : ruled ? -1.0 : 0.0;
    if (room && ruled && has(f, "waits memory")) t.saved += 2.0;
    if (room && ruled && has(f, "split norm/w 2")) t.saved += 1.0;
    for (const char* small : {"stream b2b", "kernel rope q4"}) t.saved += has(f, small) ? 0.2 : 0.0;
    if (has(f, "move v")) t.state = "NOT EQUAL", t.why = "off", t.saved = 50.0;
    if (has(f, "submit 320")) t.state = "illegal", t.why = "a group is larger";
    t.spread = 0.01, t.beats = t.saved != 0.0;
    return t;
}

void subjects() {
    pl::Form f = pl::with_change({"order tight", "split a/b 2"}, "order path");
    check(pl::form_text(f) == "order path + split a/b 2", "one order a stack: " + pl::form_text(f));
    check(pl::with_change(f, "split a/b 3").size() == 2u && pl::with_change(f, "split a/c 3").size() == 3u, "one split a kind");
    check(pl::with_change({"waits memory"}, "waits a/b").size() == 2u && pl::with_change({"waits memory"}, "waits short").size() == 1u, "waits");
    check(pl::form_from(pl::form_text(f)) == f && pl::form_from("same").empty(), "text and back");
    check(pl::form_text({}) == "same", "no change is today's step");
    pl::Facts tiled = facts();
    tiled.tiles     = true;
    for (const std::string& c : pl::changes_of(tiled)) check(c.rfind("tile", 0u) != 0u, "no form that a file cannot hold: " + c);
}

void finds_what_helps_together() {
    pl::Search s(3u, 6u);
    s.open("12", facts(), {"stream b2b"});
    std::set<std::string> seen;
    uint32_t              wrong = 0u, alone = 0u;
    for (uint32_t i = 0u; i < 150u; ++i) {
        pl::Form f;
        if (!s.next("12", f)) break;
        check(seen.insert(pl::form_text(f)).second, "a stack is tried once: " + pl::form_text(f));
        const pl::Tried t = clock_of("12", f);
        wrong += t.state != "equal" ? 1u : 0u, alone += f.size() == 1u ? 1u : 0u;
        s.learn(t);
    }
    const auto best = s.best("12", 3u);
    check(!best.empty() && best[0]->saved >= 6.2, "the stack of all that helps: " + (best.empty() ? "none" : best[0]->form));
    check(!best.empty() && best[0]->form.find("move v") == std::string::npos, "other bytes never win, however fast");
    check(wrong < 30u, "wrong changes are thrown out: " + std::to_string(wrong));
    const std::string t = s.report();
    check(t.find("| 12 | waits memory |") != std::string::npos && t.find("a group is larger") + t.find("| off |") != 2u * std::string::npos, "the report names each change and why\n" + t);
}

void table_outlives_a_start() {
    pl::Tried t = clock_of("12", {"order tight", "room 2"}), back;
    t.groups = 1200u, t.waits = 30u, t.launches = 1958u, t.why = "a \"word\"", t.refused = "split a/b: rows=12; late c/d: kept=3";
    const std::string line = pl::json(t, "build1 mg6");
    check(pl::read_tried(line, "build1 mg6", back) && back.form == t.form && back.saved == t.saved && back.beats && back.groups == 1200u && back.refused == t.refused, "a line and back: " + line);
    check(!pl::read_tried(line, "build2 mg6", back), "a line of another build counts for nothing");
    check(!pl::read_tried(line.substr(0u, line.size() / 2u), "build1 mg6", back), "half a line, cut by a kill, is no line");
    pl::Search s(3u, 6u);
    t.state = "equal", s.learn(t);
    t.step = "48", s.learn(t);
    s.open("12", facts(), {});
    pl::Form f;
    check(s.next("12", f) && pl::form_text(f) != "order tight + room 2", "what the table has is not tried again");
    check(s.best("12", 9u).size() == 1u, "and it is among the best");
    check(s.refusals().find("| 12 | split a/b: rows | 12 |") != std::string::npos, "refusals by step and rule:\n" + s.refusals());
}

// "trying" without an end: cut off from outside once is tried again; twice, or a hang, never.
void hung_is_never_again() {
    const pl::Form first{"order tight"};
    pl::Tried      t;
    t.step = "12", t.form = pl::form_text(first), t.state = "trying";
    const auto next_is = [&](pl::Search& s) {
        s.open("12", facts(), {});
        for (uint32_t i = 0u; i < 40u; ++i) {
            pl::Form f;
            if (!s.next("12", f)) return false;
            if (f == first) return true;
            s.learn(clock_of("12", f));
        }
        return false;
    };
    pl::Search once(1u, 6u), twice(1u, 6u), hung(1u, 6u);
    once.learn(t), twice.learn(t), twice.learn(t);
    check(next_is(once), "cut off once: tried again");
    check(!next_is(twice), "cut off twice: never again");
    t.state = "hung", hung.learn(t);
    check(!next_is(hung), "hung: never again");
}

void ranker_only_orders() {
    pl::Ranker             r;
    std::vector<pl::Tried> all;
    for (const char* c : {"stream b2b", "kernel rope q4", "submit 320"}) all.push_back(clock_of("12", {c}));
    std::vector<const pl::Tried*> rows;
    for (const pl::Tried& t : all) rows.push_back(&t);
    r.fit(rows);
    check(r.guess("12", {"stream b2b"}) > 0.0 && r.guess("12", {"submit 320"}) < 0.0, "good changes rank before refused ones");
    check(r.guess("48", {"stream b2b"}) > 0.0, "another step learns from this one");
    check(r.guess("12", {"never seen"}) == 0.0, "a new change is neither");
}

void loser_is_stopped() {
    double      ms = 10.0;
    uint32_t    runs = 0u;
    pl::Bench   b;
    pl::Outputs base;
    base.memory = {1u};
    b.build   = [](const pl::Variant&, std::string&, std::string*) { return true; };
    b.run     = [&](bool trial, double& out, std::string*) { return ++runs, out = trial ? ms : 9.0, true; };
    b.dirty   = [](std::string*) { return true; };
    b.outputs = [&](pl::Outputs& o, std::string*) { return o = base, true; };
    pl::Row row;
    pl::Ask ask;
    ask.look = 6u;
    check(pl::play_one(b, pl::Variant{}, base, ask, row, nullptr) && row.score.runs == 6u && row.score.saved < 0.0, "a clear loser is timed 6 runs a side");
    ms = 8.0;
    check(pl::play_one(b, pl::Variant{}, base, ask, row, nullptr) && row.score.runs == 20u && row.score.beats, "a winner always 20");
}

}  // namespace

int main() {
    subjects(), finds_what_helps_together(), table_outlives_a_start(), hung_is_never_again(), ranker_only_orders(), loser_is_stopped();
    std::printf("%s: %d failures\n", g_bad == 0 ? "PASS" : "FAIL", g_bad);
    return g_bad == 0 ? 0 : 1;
}
