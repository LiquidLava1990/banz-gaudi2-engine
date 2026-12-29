// SPDX-License-Identifier: Apache-2.0
// The foundry's search (core, any model): stacks changes of a recorded step (variant.hpp) on each other, keeps the best few
// stacks of every step size, goes on from them, takes changes out again and joins two good stacks. Nothing here gives a verdict: the
// step player times and compares each stack against today's step (play.hpp); a ranker learnt from the table only orders the tries.
//
// The table is a file of JSON lines, and a later start goes on where this one stopped. A stack stands in it before it runs: one
// that was cut off is tried once more, one that hung the card or was cut off twice never again.
#pragma once

#include "banz/core/player/play.hpp"

#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace banz::core::player {

using Form = std::set<std::string>;  // the changes of a stack, each a variant's text; empty: today's step
std::string form_text(const Form& f);
Form        form_from(const std::string& text);
// What a change decides: two changes with the same subject never stand in one stack ("order", "split <kind>").
std::string subject_of(const std::string& change);
// Puts a change in, in the place of one about the same subject.
Form with_change(Form f, const std::string& change);

// Every change the facts of a step allow, the likely ones first.
std::vector<std::string> changes_of(const Facts& f);
// Stacks to begin with: each rule that opens the way for others, and `known`, changes that won alone before.
std::vector<Form> first_stacks(const std::vector<std::string>& changes, const std::vector<std::string>& known);

struct Tried {
    std::string step, form;
    std::string state;  // trying, equal, close, NOT EQUAL, illegal, slow (stopped early: it loses), hung (the bench failed)
    double      saved = 0.0, spread = 0.0, base_ms = 0.0;
    bool        beats = false;
    uint32_t    groups = 0u, waits = 0u, launches = 0u;
    std::string why, refused;  // refused: "<rule>: <why>=<launches>" of what a rule left as it was, by "; "

    double part() const noexcept { return base_ms > 0.0 ? 100.0 * saved / base_ms : 0.0; }  // percent off today's step
    bool   counts() const noexcept { return beats && (state == "equal" || state == "close") && saved > 0.0; }
};
std::string json(const Tried& t, const std::string& key);
bool        read_tried(const std::string& line, const std::string& key, Tried& out);  // false: not of this key, or no line of a table

// Gains as a sum over the changes of a stack, fitted to the table (least squares with a pull to 0).
class Ranker {
public:
    void   fit(const std::vector<const Tried*>& rows);
    double guess(const std::string& step, const Form& f) const;

private:
    static std::vector<std::string> marks(const std::string& step, const Form& f);
    std::map<std::string, double> weight_;
};

class Search {
public:
    Search(uint32_t seed, uint32_t keep) : dice_(seed), keep_(keep) {}

    void open(const std::string& step, const Facts& facts, const std::vector<std::string>& known);
    // The next stack to time at this step; false when nothing new comes to mind.
    bool next(const std::string& step, Form& out);
    void learn(const Tried& t);
    // The best stacks that count, best first.
    std::vector<const Tried*> best(const std::string& step, size_t n) const;
    const std::vector<Tried>& rows() const noexcept { return rows_; }

    // What each change gave: tried, refused with its reasons, wrong, and the median of its stacks against the same without it.
    std::string report() const;
    // Which rule left launches as they were, why, and how many over all stacks of a step; most first.
    std::string refusals() const;

private:
    struct Step {
        std::vector<std::string> changes;
        std::vector<Form>        first;
        std::set<std::string>    out;  // changes that are refused or leave other bytes by themselves
    };
    bool fresh(const std::string& step, const Form& f) const;
    std::vector<Form> ideas(const std::string& step, const Step& s);
    Form one_idea(const Step& s, const std::vector<Form>& parents, const std::vector<Form>& others);
    void judge_change(const Tried& t);

    std::mt19937                        dice_;
    uint32_t                            keep_, since_fit_ = 0u;
    std::map<std::string, Step>         steps_;
    std::vector<Tried>                  rows_;
    std::map<std::string, size_t>       at_;  // "<step> <form>" to its row
    Ranker                              ranker_;
};

}  // namespace banz::core::player
