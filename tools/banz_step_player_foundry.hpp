// SPDX-License-Identifier: Apache-2.0
// The step player's foundry: the search of core/player/forge_search.hpp on real recorded steps, judged by the player itself (play_one),
// in slices over several steps, from one table file that outlives a start. The best form of each step is written down as a file
// (core/player/step_file.hpp) that a fresh start plays with "file <path>".
#pragma once

#include "banz/core/decoder/step_bench.hpp"
#include "banz/core/player/forge_search.hpp"

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace banz::step_player {

namespace pl = banz::core::player;

// A stop asked from outside (the card is wanted): the try that runs is finished and written down, then the tool ends well.
inline volatile std::sig_atomic_t& stop_asked() {
    static volatile std::sig_atomic_t asked = 0;
    return asked;
}

struct ForgeAsk {
    std::string              folder, key;  // where table.jsonl and best.<step>.txt lie; what the table's lines have to come from
    std::vector<std::string> known;        // changes that won alone before
    uint32_t                 runs = 20u, tries = 0u, seed = 1u;  // tries: at most so many a start (0: the clock ends it)
    double                   bar = 0.0;
    bool                     dry = false;
};

class Forge {
public:
    using Clock = std::chrono::steady_clock;
    Forge(ForgeAsk ask, core::decoder::StepBench& bench) : ask_(std::move(ask)), bench_(bench), search_(ask_.seed, kKeep) {}

    bool open(std::string* err) {
        std::ifstream in(table());
        uint32_t      kept = 0u, other = 0u;
        pl::Tried     t;
        for (std::string line; std::getline(in, line);) {
            if (!pl::read_tried(line, ask_.key, t)) ++other;
            else if (t.form != "same" && t.form.rfind("drop", 0u) != 0u) search_.learn(t), ++kept;
        }
        out_.open(table(), std::ios::app);
        std::printf("[FORGE] table: %u tries kept, %u lines of another key or no table lines\n", kept, other);
        return out_.good() || (*err = "no table at " + table(), false);
    }

    // Tries at the step the bench took last, for so many seconds. False: the bench failed, nothing more may run.
    bool slice(const std::string& step, double seconds, std::string* err) {
        const auto from = Clock::now();
        if (seen_.insert(step).second && !begin(step, err)) return false;
        bench_.prices(prices_[step]);
        pl::Form form;
        while (!over() && since(from) < seconds && search_.next(step, form)) {
            pl::Tried t;
            if (tries_ % kSameEach == kSameEach - 1u && !same(step, err)) return false;
            if (!one(step, pl::form_text(form), ask_.runs, t, err)) return false;
            ++tries_;
            if ((t.counts() || (ask_.dry && t.state == "equal")) && !keep_best(step, t, err)) return false;
        }
        return true;
    }

    // The best few of the step once more, with twice the runs: the one that holds best is the one written down.
    bool finish(const std::string& step, std::string* err) {
        std::vector<std::string> few;
        for (const pl::Tried* t : search_.best(step, kAgain)) few.push_back(t->form);
        best_[step] = 0.0;
        bench_.prices(prices_[step]);
        for (const std::string& form : few) {
            pl::Tried t;
            if (stop_asked() != 0) break;
            if (!one(step, form, 2u * ask_.runs, t, err) || (t.counts() && !keep_best(step, t, err))) return false;
        }
        return paths(step, err);
    }

    bool over() const { return stop_asked() != 0 || (ask_.tries > 0u && tries_ >= ask_.tries); }

    // What the table says as a whole. False: a control failed, no line of it counts.
    bool report(std::string* why) const {
        std::printf("%s\n%s", search_.report().c_str(), search_.refusals().c_str());
        for (const auto& [step, base] : base_) {
            const auto top = search_.best(step, 1u);
            std::printf("[BEST] %s: %s, saved %.3f ms = %.2f percent of %.3f ms, floor of the clock %.3f ms\n", step.c_str(), top.empty() ? "nothing beats today" : top[0]->form.c_str(),
                        top.empty() ? 0.0 : top[0]->saved, top.empty() ? 0.0 : top[0]->part(), base, floor_.at(step));
        }
        std::printf("[FORGE] %u tries in this start, %zu in the table\n", tries_, search_.rows().size());
        return ask_.dry || pl::controls_hold(controls_, *why);
    }

private:
    static constexpr uint32_t kKeep = 6u, kSameEach = 25u, kLook = 6u;
    static constexpr size_t   kAgain = 3u;

    static double since(Clock::time_point from) { return std::chrono::duration<double>(Clock::now() - from).count(); }
    std::string   table() const { return ask_.folder + "/table.jsonl"; }

    // The first time at a step: how long its launches take alone, then the controls. A fault planted into a form of the rules has to be
    // called as well as one planted into today's.
    bool begin(const std::string& step, std::string* err) {
        const auto from = Clock::now();
        if (!bench_.measure(kRounds, err)) return false;
        std::printf("[FORGE] %s: %zu kinds of launches measured in %.1f s\n", step.c_str(), bench_.prices().size(), since(from));
        prices_[step] = bench_.prices();
        const std::string drop = "drop " + bench_.facts().first_kernel;
        if (!same(step, err) || !control(step, drop, err) || !control(step, drop + " + room 2 + order tight + waits memory", err)) return false;
        search_.open(step, bench_.facts(), ask_.known);
        return time_of(step, err);
    }

    // The first output of a step, before any search: the whole of its time as a list (step_rules.hpp).
    bool time_of(const std::string& step, std::string* err) {
        pl::StepPlan today;
        if (!bench_.today(today, err)) return false;
        const std::string list = pl::time_list(today, prices_[step], base_[step]);
        std::ofstream(ask_.folder + "/time." + step + ".txt") << list;
        const size_t at = list.find("unknown | ");
        std::printf("[TIME] %s: %s in time.%s.txt\n", step.c_str(), list.substr(at, list.find('\n', at) - at).c_str(), step.c_str());
        return true;
    }

    bool control(const std::string& step, const std::string& text, std::string* err) {
        pl::Row row;
        if (!played(step, text, ask_.runs, row, err)) return false;
        if (row.verdict != pl::Verdict::kIllegal) {
            if (row.variant.kind == pl::Kind::kStack) row.variant.kind = pl::Kind::kDrop;  // a planted fault, whatever it stands in
            controls_.push_back(row);
        }
        std::printf("[CONTROL] %s | %s | %s | saved %.3f spread %.3f of %.3f ms%s%s\n", step.c_str(), text.c_str(), pl::verdict_name(row.verdict), row.score.saved,
                    row.score.spread, row.score.base_ms, row.why.empty() ? "" : " | ", row.why.c_str());
        if (text == "same") base_[step] = row.score.base_ms, floor_[step] = std::max(floor_[step], std::abs(row.score.saved));
        std::string why;
        const bool  bad = row.verdict == pl::Verdict::kIllegal || (row.verdict == pl::Verdict::kEqual) != (text == "same");
        return ask_.dry || !bad || (*err = step + ": the control '" + text + "' came out as " + pl::verdict_name(row.verdict), false);
    }
    bool same(const std::string& step, std::string* err) { return control(step, "same", err); }

    bool played(const std::string& step, const std::string& text, uint32_t runs, pl::Row& row, std::string* err) {
        pl::Variant v;
        row.step = step;
        return pl::parse_variant(text, v, err) && pl::play_one(bench_.bench(), v, bench_.base(), {ask_.dry ? 1u : runs, ask_.bar, ask_.dry ? 0u : kLook}, row, err);
    }

    bool one(const std::string& step, const std::string& form, uint32_t runs, pl::Tried& t, std::string* err) {
        const auto from = Clock::now();
        t               = pl::Tried{};
        t.step = step, t.form = form, t.state = "trying";
        note(t);
        pl::Row row;
        if (!played(step, form, runs, row, err)) {
            t.state = "hung", t.why = err == nullptr ? "" : *err;
            return note(t), false;
        }
        const auto& b = bench_.built();
        const bool  early = !ask_.dry && row.verdict != pl::Verdict::kIllegal && row.score.runs > 0u && row.score.runs < runs;
        t.state = early ? "slow" : pl::verdict_name(row.verdict), t.why = row.why, t.refused = refused(b.log);
        t.saved = row.score.saved, t.spread = row.score.spread, t.base_ms = row.score.base_ms, t.beats = row.score.beats;
        t.groups = b.groups, t.waits = b.waits, t.launches = b.launches;
        note(t), search_.learn(t);
        std::printf("[TRY] %s | %s | %s | saved %.3f spread %.3f of %.3f ms | %u groups %u waits | %.2f s%s%s\n", step.c_str(), form.c_str(), t.state.c_str(), t.saved, t.spread,
                    t.base_ms, t.groups, t.waits, since(from), t.why.empty() ? "" : " | ", t.why.c_str());
        std::fflush(stdout);
        return true;
    }
    void note(const pl::Tried& t) { out_ << pl::json(t, ask_.key) << std::endl; }

    static std::string refused(const pl::RuleLog& log) {
        std::string out;
        for (const auto& [what, n] : log.refused) out += (out.empty() ? "" : "; ") + what + "=" + std::to_string(n);
        return out;
    }

    // The form built last as a file, when it is the best of its step so far in this start; without a card the last one.
    bool keep_best(const std::string& step, const pl::Tried& t, std::string* err) {
        if (!ask_.dry && t.saved <= best_[step]) return true;
        std::string text;
        if (bench_.built().groups == 0u) return std::printf("[FORGE] %s: '%s' is made without the rules: no file, its text is its form\n", step.c_str(), t.form.c_str()), true;
        if (!bench_.file_text(text, err)) return std::printf("[FORGE] %s: no file of '%s': %s\n", step.c_str(), t.form.c_str(), err->c_str()), true;
        std::ofstream(ask_.folder + "/best." + step + ".txt") << text;
        best_[step]      = t.saved;
        best_plan_[step] = bench_.built().plan;
        return true;
    }

    // Where the time of the step has to go one after another: today's form and the best one.
    bool paths(const std::string& step, std::string* err) {
        pl::StepPlan today;
        if (!bench_.today(today, err)) return false;
        path_line(step + " today", today, prices_[step]);
        if (best_plan_.count(step) != 0u) path_line(step + " best", best_plan_[step], prices_[step]);
        return true;
    }
    static void path_line(const std::string& name, const pl::StepPlan& plan, const pl::Prices& prices) {
        const pl::LongestPath                       p = pl::longest_path(plan, prices);
        std::vector<std::pair<double, std::string>> most;
        for (const auto& [kind, us] : p.kinds) most.emplace_back(us, kind);
        std::sort(most.rbegin(), most.rend());
        std::printf("[PATH] %s: %zu groups, longest path %.2f ms, of it waits %.2f ms:", name.c_str(), plan.groups.size(), p.us / 1000.0, p.waits_us / 1000.0);
        for (size_t i = 0u; i < most.size() && i < 12u; ++i) std::printf("%s %s %.2f", i == 0u ? "" : ",", most[i].second.c_str(), most[i].first / 1000.0);
        std::printf("\n");
    }

    static constexpr uint32_t         kRounds = 3u;
    ForgeAsk                          ask_;
    core::decoder::StepBench&         bench_;
    pl::Search                        search_;
    std::ofstream                     out_;
    std::set<std::string>             seen_;
    std::map<std::string, double>     best_, base_, floor_;
    std::map<std::string, pl::StepPlan> best_plan_;
    std::map<std::string, pl::Prices> prices_;
    std::vector<pl::Row>              controls_;
    uint32_t                          tries_ = 0u;
};

}  // namespace banz::step_player
