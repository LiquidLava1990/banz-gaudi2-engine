// SPDX-License-Identifier: Apache-2.0
// CTests core_step_forms_rules, _serve, _nearest, _check, _refuse and _drafter: a rank that runs its steps in the form a file names (core/decoder/step_forms.hpp).
// "rules": a launch more in a finished plan, and buffers that share a place. The others: the player of test_core_step_player.cpp writes the file,
// a rank of its own takes it at its start on the made up card; every logit has to equal the step of a rank without files.
#define BANZ_STEP_PLAYER_MAIN test_core_step_player_main
#include "test_core_step_player.cpp"

#include "block_drafter_reference.hpp"

#include "banz/core/decoder/step_forms.hpp"

#include <unistd.h>

#include <filesystem>

namespace {

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------------------- the rules

pl::Job job(uint32_t origin, std::vector<uint64_t> reads, std::vector<uint64_t> writes) {
    pl::Job j;
    j.origin = origin, j.known = true, j.op.engine_group = ge::kScalGroupTpc;
    for (const uint64_t a : reads) j.reads.push_back({a, a + 64u, 0u, 0u});
    for (const uint64_t a : writes) j.writes.push_back({a, a + 64u, 0u, 0u});
    return j;
}

// A step 0 writes a, 1 writes b, 2 reads a and writes c, 3 writes a again; the form runs 1 last. One launch more in the middle of it.
pl::StepPlan small_plan() {
    pl::StepPlan p;
    p.jobs   = {job(0u, {}, {1000u}), job(3u, {1000u}, {3000u}), job(4u, {}, {1000u}), job(1u, {}, {2000u})};
    p.groups = {{{0u}, {}}, {{1u}, {0u}}, {{2u}, {1u}}, {{3u}, {2u}}};
    return p;
}

bool proved(const pl::StepPlan& p, std::string& why) {
    std::vector<sc::StepListChain>     chains;
    std::vector<std::vector<uint32_t>> jobs;
    return pl::chains_of_plan(p, 0u, chains, jobs, why);
}

void one_launch_more() {
    std::string  why;
    pl::StepPlan p = small_plan();
    check(proved(p, why), "the form alone: " + why);
    check(pl::add_launch(p, job(2u, {1000u}, {5000u}), why), "a reader of a finds its place: " + why);
    check(p.groups.size() == 5u && p.groups[1].jobs == std::vector<uint32_t>{4u} && p.groups[1].after == std::vector<uint32_t>{0u}, "right behind the writer");
    check(p.groups[2].after == std::vector<uint32_t>{0u} && p.groups[3].after == std::vector<uint32_t>({1u, 2u}) && p.groups[4].after == std::vector<uint32_t>{3u}, "who writes a next waits for it, the others move on");
    check(proved(p, why), "and the proof holds: " + why);
    p = small_plan();
    check(!pl::add_launch(p, job(2u, {2000u, 1000u}, {5000u}), why) && why.find("no place") != std::string::npos, "one that needs b, which now runs last, finds none: " + why);
    p.groups[2].after.clear();
    check(!proved(p, why) && why.find("does not wait") != std::string::npos, "a lost wait is no proof: " + why);
}

void shared_places() {
    constexpr uint64_t kA = 1ull << 44u, kB = kA + (1ull << 28u), kTo = 1ull << 40u, kSize = 4096u;
    const auto step = [&](uint64_t a, uint64_t b, uint64_t other) {
        sc::StepListPiece p;
        p.groups = {{launch_over({{a, kSize}})}, {launch_over({{a, kSize}}), launch_over({{other, 64u}})}, {launch_over({{b, kSize}})}};
        return std::vector<sc::StepListPiece>{p};
    };
    std::string why;
    check(pl::places_hold(step(kA, kB, 64u), step(kTo, kTo, 64u), {{"a", kA, kSize, kTo}, {"b", kB, kSize, kTo}}, why), "one after the other may share: " + why);
    check(!pl::places_hold(step(kA, kB, 64u), step(kTo, kTo, kTo + 128u), {{"a", kA, kSize, kTo}, {"b", kB, kSize, kTo}}, why), "another launch's memory beside a's last use: " + why);
    std::vector<sc::StepListPiece> two = step(kA, kB, 64u), placed = step(kTo, kTo + 64u, 64u);
    two[0].groups.push_back({launch_over({{kA, kSize}})}), placed[0].groups.push_back({launch_over({{kTo, kSize}})});
    check(!pl::places_hold(two, placed, {{"a", kA, kSize, kTo}, {"b", kB, kSize, kTo + 64u}}, why) && why.find("shares its place") != std::string::npos, "two in use at once: " + why);
}

// ---------------------------------------------------------------------------------------- a rank with files

struct Folder {
    fs::path at = fs::temp_directory_path() / ("step_forms_" + std::to_string(::getpid()));
    Folder() { fs::remove_all(at), fs::create_directories(at); }
    ~Folder() { fs::remove_all(at); }
    void put(const std::string& name, const std::string& text) const { std::ofstream(at / name) << text; }
};

// What the code under it says on stderr.
template <typename Fn>
std::string said(const Folder& f, Fn&& fn) {
    const std::string path = (f.at / "stderr.log").string();
    std::fflush(stderr);
    const int was = ::dup(2);
    std::FILE* to = std::fopen(path.c_str(), "w");
    ::dup2(::fileno(to), 2);
    fn();
    std::fflush(stderr);
    ::dup2(was, 2), ::close(was), std::fclose(to);
    std::ifstream     in(path);
    std::stringstream text;
    text << in.rdbuf();
    std::string out, line;
    while (std::getline(text, line)) if (line.rfind("[STEP_FORM]", 0u) == 0u) out += line + "\n";
    return out;
}

struct Case {
    std::vector<Step>   prompts;
    std::vector<Step>   steps;  // the size the file is of, and one it is not of
};
Case case_of(const Player& p) {
    Case c;
    for (int32_t chat = 0; chat < 4; ++chat) c.prompts.push_back({rows_of(p.text, 0u, 20u + uint32_t(chat), chat), 1u});
    c.steps.push_back({p.decode(), 4u});
    c.steps.push_back({p.decode(), 4u});
    std::vector<dec::StepRow> three = p.decode();
    three.pop_back();
    c.steps.push_back({three, 3u});
    return c;
}

struct Served {
    std::vector<Logits> logits;
    std::string         lines;
    uint32_t            compiles = 0u, side_by_side = 0u;
};

Served serve(const Player& p, const Case& c, const Folder* files, const std::string& tag) {
    setenv("BANZ_CORE_DECODER_MATRIX_ATTN", "1", 1);
    Ranks  r(p.m, {1u, sc::StepListMode::kBarrier});
    unsetenv("BANZ_CORE_DECODER_MATRIX_ATTN");
    Served out;
    const auto run = [&] {
        std::string why;
        if (files != nullptr && !r.rigs[0]->rank.use_forms(files->at.string(), r.rigs[0]->port, why)) std::fprintf(stderr, "[STEP_FORM] off: %s\n", why.c_str());
        play(r, c.prompts, tag);
        check(r.crew.warm({{c.steps[0].rows, 4u}, {c.steps[2].rows, 3u}}, &why), tag + ": " + why);
        out.logits = play(r, c.steps, tag);
    };
    out.lines    = files != nullptr ? said(*files, run) : (run(), "");
    out.compiles = r.cards[0]->compiles, out.side_by_side = r.cards[0]->side_by_side;
    return out;
}

std::string file_of(Player& p, const std::string& form) {
    std::string text, err;
    check(play_line(p, form).verdict == pl::Verdict::kEqual && p.bench->file_text(text, &err), "a file of " + form + ": " + err);
    return text;
}

bool has(const std::string& text, const std::string& what) { return text.find(what) != std::string::npos; }

void serves() {
    const auto  p = ready_player();
    std::string err;
    check(p->bench->take(p->decode(), 4u, &err), "a step of four chats: " + err);
    const Case   c    = case_of(*p);
    const Served want = serve(*p, c, nullptr, "without files");
    const Folder f;
    f.put("notes.txt", "no form\n");
    const Served empty = serve(*p, c, &f, "a folder without a form");
    check(empty.logits == want.logits && empty.compiles == want.compiles && has(empty.lines, "off: no file in"), "nothing to use: as today, and it is said: " + empty.lines);
    for (const char* form : {"room 2 + order tight + waits memory", "room 2 + order path + waits memory + stream b2b + submit 60"}) {
        f.put("best.4.txt", file_of(*p, form));
        const Served got = serve(*p, c, &f, form);
        check(got.logits == want.logits, std::string(form) + ": every logit equals the step in today's form");
        check(has(got.lines, "rows=4 logits=4 file=best.4.txt launches=") && has(got.lines, "own=0") && has(got.lines, "waits proved"), "the applied form is said: " + got.lines);
        check(has(got.lines, "rows=3 logits=3 rules=best.4.txt"), "a size without a file takes the file's rules: " + got.lines);
        check(got.side_by_side != want.side_by_side, "and the card runs another list");
        std::printf("[INFO] %s: %s", form, got.lines.c_str());
    }
}

std::string with_says(const std::string& file, const std::string& says) {
    const size_t at = file.find("\nsays ") + 6u;
    return file.substr(0u, at) + says + file.substr(file.find('\n', at));
}

// A size without a file takes the rules of the nearest one, on its own launches; a rule for a launch it does not have is said.
void takes_rules() {
    const auto  p = ready_player();
    std::string err;
    check(p->bench->take(p->decode(), 4u, &err), "a step of four chats: " + err);
    const Case        c    = case_of(*p);
    const Served      want = serve(*p, c, nullptr, "without files");
    const std::string good = file_of(*p, "room 2 + order tight + waits memory");
    const Folder      f;
    f.put("best.4.txt", with_says(good, "room 2 + order tight + waits memory + late no_such/launch"));
    const Served got = serve(*p, c, &f, "rules");
    check(got.logits == want.logits, "rules: every logit equals the step in today's form");
    check(has(got.lines, "rows=4 logits=4 file=best.4.txt") && has(got.lines, "rows=3 logits=3 rules=best.4.txt") && has(got.lines, "not in this step: late no_such/launch"),
          "the file for its own size, its rules for the other: " + got.lines);
    f.put("best.4.txt", with_says(good, "same"));
    const Served none = serve(*p, c, &f, "no rules");
    check(has(none.lines, "gives no rules") && has(none.lines, "rows=3 logits=3 as today: best.4.txt: file: "), "a file without rules gives none: " + none.lines);
}

// The check at the start: a form that leaves other bytes than today's step is not used.
void checks_bytes() {
    const auto  p = ready_player();
    std::string err;
    check(p->bench->take(p->decode(), 4u, &err), "a step of four chats: " + err);
    const Case        c      = case_of(*p);
    const Served      want   = serve(*p, c, nullptr, "without files");
    const std::string good   = file_of(*p, "room 2 + order tight + waits memory"), planted = with_says(good, "drop rms_norm_bf16 + order tight + waits memory");
    const Folder      f;
    f.put("best.4.txt", planted);
    check(has(serve(*p, c, &f, "no check").lines, "left out: it leaves a launch out"), "without the check no form may leave a launch out");
    for (const char* how : {"1", "fast"}) {
        setenv("BANZ_CORE_DECODER_STEP_FORMS_CHECK", how, 1);
        f.put("best.4.txt", planted);
        const Served got = serve(*p, c, &f, "a planted loss");
        check(got.logits == want.logits && has(got.lines, "rows=3 logits=3 THE FORM LEAVES OTHER BYTES") && has(got.lines, "rows=3 logits=3 as today: "), "a lost launch is called: " + got.lines);
        f.put("best.4.txt", good);
        const Served held = serve(*p, c, &f, "checked");
        const bool   slow = std::string(how) == "fast" && has(held.lines, "check: slower, today ");  // the made up card keeps no time
        check(held.logits == want.logits && !has(held.lines, "OTHER BYTES") && (slow || has(held.lines, "rows=3 logits=3 checked: equal bytes, today ")), "a good form holds: " + held.lines);
    }
    unsetenv("BANZ_CORE_DECODER_STEP_FORMS_CHECK");
}

// Whatever is wrong with a file, its step size runs in today's form, chain for chain.
void refuses() {
    const auto  p = ready_player();
    std::string err;
    check(p->bench->take(p->decode(), 4u, &err), "a step of four chats: " + err);
    const Case        c    = case_of(*p);
    const Served      want = serve(*p, c, nullptr, "without files");
    const std::string good = with_says(file_of(*p, "room 2 + order tight + waits memory"), "same");
    const auto        gone = [&](const std::string& text, const std::string& reason, const std::string& tag) {
        const Folder f;
        f.put("best.4.txt", text);
        const Served got = serve(*p, c, &f, tag);
        check(got.logits == want.logits && got.compiles == want.compiles && got.side_by_side == want.side_by_side, tag + ": the step is today's");
        check(has(got.lines, reason) && !has(got.lines, "waits proved"), tag + " is said: " + got.lines);
    };
    const size_t      mid = good.find("\ngroup ", good.size() / 2u), end = good.find('\n', mid + 1u);
    gone(good.substr(0u, mid) + "\ngroup" + good.substr(end), "wait", "a lost wait");
    const size_t      cut = good.rfind("\njob ");
    gone(good.substr(0u, cut) + good.substr(good.find('\n', cut + 1u)), "left out: step file", "a cut file");
    std::string other = good;
    other.replace(other.find("\njob whole | matrix 4x") + 21u, 1u, "9");
    gone(other, "has no launch", "a launch of another size");
    const size_t one = good.find("\nplace "), at = good.find(" room ", one) + 6u, two = good.find(" room ", at) + 6u;
    const std::string first = good.substr(at, good.find('\n', at) - at);
    gone(good.substr(0u, two) + first + good.substr(good.find('\n', two)), "shares its place", "two buffers in one place");
    std::string build = good;
    build.replace(build.find("\nrecord same"), 12u, "\nrecord kernel rms_norm_bf16 absent");
    gone(build, "left out: no kernel build", "a build that is not there");
    std::string input = good;
    input.insert(one, "\nplace step.token_ids room 0");
    gone(input, "no layer of this step has", "a buffer the host fills");
}

// The same rank with a block drafter beside it: its launches are none of the file's and go in between.
void beside_drafter() {
    setenv("BANZ_CORE_DECODER_MATRIX_ATTN", "1", 1);
    const Shape m = banz::testing::drafted_target();
    Player      p(m);
    std::string err;
    check(p.bench->take(p.decode(), 4u, &err), "a step of four chats: " + err);
    const Folder f;
    f.put("best.4.txt", file_of(p, "room 2 + order tight + waits memory"));
    const Case          c = case_of(p);
    std::vector<Logits> logits[2];
    std::vector<std::vector<int32_t>> drafts[2];
    std::string         lines;
    for (const bool forms : {false, true}) {
        const MemorySource                 w(m);
        const banz::testing::DrafterShape  d;
        const banz::testing::DrafterSource dw{d, m.hidden, m.vocab};
        Rig                                rig{2ull << 30u};
        banz::RankOrderReduce              reduce(1u);
        const Setup                        how{1u, sc::StepListMode::kBarrier};
        dec::RankOptions                   o;
        o.context = kContext, o.slots = kSlots, o.max_rows = kStepRows, o.block_drafts = true;
        if (!rig.start(banz::testing::with_drafter(spec_text(m), d), w, o, err) || !rig.rank.load_drafter(dw, 2u, &err)) return check(false, "drafter start: " + err);
        ChainCard card(rig, reduce, how, 0u);
        rig.rank.set_chain(card.link());
        lines += said(f, [&] {
            bool        fits = false;
            std::string why;
            if (forms) check(rig.rank.use_forms(f.at.string(), rig.port, why), "the files: " + why);
            std::vector<Step> all = c.prompts;
            all.insert(all.end(), c.steps.begin(), c.steps.end());
            for (size_t i = 0u; i < all.size(); ++i) {
                if (i == c.prompts.size()) check(rig.rank.prepare(all[i].rows, all[i].logit_rows, rig.port, fits, &why) && fits, "chains at the start: " + why);
                check(rig.rank.step(all[i].rows, all[i].logit_rows, rig.port, {}, {}, &why), "a step: " + why);
                logits[forms].emplace_back(all[i].logit_rows);
                for (uint32_t row = 0u; row < all[i].logit_rows; ++row) rig.rank.logits(row, logits[forms].back()[row], &why);
            }
            const dec::StepRow  last = c.steps[0].rows[1];
            const dec::DraftSeat seat{last.slot, last.position + 1, last.token};
            check(rig.rank.draft({&seat, 1u}, 3u, rig.port, drafts[forms], &why), "a draft: " + why);
        });
    }
    unsetenv("BANZ_CORE_DECODER_MATRIX_ATTN");
    check(has(lines, "file=best.4.txt") && !has(lines, "own=0"), "the form is taken with the drafter's launches in it: " + lines);
    check(logits[0] == logits[1] && drafts[0] == drafts[1], "same logits, same drafts");
    std::printf("[INFO] %s", lines.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    const std::string part = argc > 1 ? argv[1] : "rules";
    if (part == "rules") one_launch_more(), shared_places();
    if (part == "serve") serves();
    if (part == "nearest") takes_rules();
    if (part == "check") checks_bytes();
    if (part == "refuse") refuses();
    if (part == "drafter") beside_drafter();
    return report();
}
