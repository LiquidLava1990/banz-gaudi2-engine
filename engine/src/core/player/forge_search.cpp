// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/forge_search.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace banz::core::player {
namespace {

constexpr size_t kIdeas    = 60u;   // stacks thought up for one try
constexpr double kStranger = 0.2;   // tries that do not follow the ranker
constexpr double kPull     = 2.0;   // of the ranker's weights to 0
constexpr double kBadPart  = -2.0;  // percent a stack counts that is refused or leaves other bytes
constexpr uint32_t kFitEach = 8u;

std::vector<std::string> words(const std::string& text) {
    std::istringstream       in(text);
    std::vector<std::string> out;
    for (std::string w; in >> w;) out.push_back(w);
    return out;
}

bool wrong(const Tried& t) { return t.state == "illegal" || t.state == "NOT EQUAL" || t.state == "hung"; }

std::string clean(std::string s) {
    std::replace_if(s.begin(), s.end(), [](char c) { return c == '"' || c == '\\' || c == '\n'; }, '\'');
    return s;
}

bool field(const std::string& line, const std::string& name, std::string& out) {
    const std::string mark = "\"" + name + "\":";
    const size_t      at   = line.find(mark);
    if (at == std::string::npos) return false;
    size_t from = at + mark.size();
    const bool text = from < line.size() && line[from] == '"';
    const size_t end = text ? line.find('"', ++from) : line.find_first_of(",}", from);
    if (end == std::string::npos) return false;
    return out = line.substr(from, end - from), true;
}

double number(const std::string& line, const std::string& name) {
    std::string text;
    return field(line, name, text) ? std::strtod(text.c_str(), nullptr) : 0.0;
}

void add(std::vector<std::string>& to, const std::string& change) {
    Variant v;
    if (parse_variant(change, v, nullptr)) to.push_back(v.text);
}

double middle(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : (v[(v.size() - 1u) / 2u] + v[v.size() / 2u]) / 2.0;
}

}  // namespace

std::string form_text(const Form& f) {
    std::string out;
    for (const std::string& c : f) out += (out.empty() ? "" : " + ") + c;
    return out.empty() ? "same" : out;
}

Form form_from(const std::string& text) {
    Form    out;
    Variant v;
    if (parse_variant(text, v, nullptr)) for (const Variant* p : parts_of(v)) if (p->kind != Kind::kSame) out.insert(p->text);
    return out;
}

std::string subject_of(const std::string& change) {
    const std::vector<std::string> w = words(change);
    if (w.size() < 2u) return change;
    if (w[0] == "waits") return w[1] == "memory" || w[1] == "short" ? "waits" : change;
    if (w[0] == "split" || w[0] == "kernel") return w[0] + " " + w[1];
    if (w[0] == "box") return w[0] + " " + w[1] + " " + w[2];
    if (w[0] == "move" || w[0] == "late" || w[0] == "stream") return change;
    return w[0];
}

Form with_change(Form f, const std::string& change) {
    const std::string subject = subject_of(change);
    std::erase_if(f, [&](const std::string& c) { return subject_of(c) == subject; });
    f.insert(change);
    return f;
}

std::vector<std::string> changes_of(const Facts& f) {
    std::vector<std::string> out;
    for (const char* c : {"room 2", "order tight", "waits memory", "order path", "waits short", "room 3", "stream b2b"}) add(out, c);
    for (const auto& [kernel, tag] : f.builds) add(out, "kernel " + kernel + " " + tag);
    for (const std::string& b : f.buffers) add(out, "move " + b);
    for (const Facts::Work& w : f.works) if (w.parts) add(out, "split " + w.kind + " 2");
    for (const Facts::Work& w : f.works) add(out, "waits " + w.kind);
    for (const Facts::Work& w : f.works) add(out, "late " + w.kind);
    for (const Facts::Work& w : f.works) {
        if (w.parts) add(out, "split " + w.kind + " 3"), add(out, "split " + w.kind + " 4"), add(out, "split " + w.kind + " 2:0");
    }
    for (const char* c : {"stream start0", "submit 320", "submit 480", "submit 900", "submit 1280"}) add(out, c);
    // Not `tile`: its tables lie in memory of their own, which no file names (step_file.hpp).
    for (const Variant& v : automatic_list(f)) if (v.kind == Kind::kCut || v.kind == Kind::kBox) out.push_back(v.text);
    return out;
}

std::vector<Form> first_stacks(const std::vector<std::string>& changes, const std::vector<std::string>& known) {
    Form won;
    for (const std::string& c : known) if (std::find(changes.begin(), changes.end(), c) != changes.end()) won = with_change(won, c);
    std::vector<Form> out;
    const auto        both = [&](const Form& f) {
        Form all = f;
        for (const std::string& c : won) all = with_change(all, c);
        out.push_back(f), out.push_back(all);
    };
    if (!won.empty()) out.push_back(won);
    both({"order tight"}), both({"room 2", "order tight"}), both({"room 2", "waits memory"}), both({"room 2", "order path", "waits memory"});
    return out;
}

std::string json(const Tried& t, const std::string& key) {
    char n[256];
    std::snprintf(n, sizeof(n), ",\"saved\":%.4f,\"spread\":%.4f,\"base_ms\":%.4f,\"beats\":%d,\"groups\":%u,\"waits\":%u,\"launches\":%u", t.saved, t.spread,
                  t.base_ms, t.beats ? 1 : 0, t.groups, t.waits, t.launches);
    return "{\"key\":\"" + clean(key) + "\",\"step\":\"" + clean(t.step) + "\",\"form\":\"" + clean(t.form) + "\",\"state\":\"" + clean(t.state) + "\"" + n +
           ",\"why\":\"" + clean(t.why) + "\",\"refused\":\"" + clean(t.refused) + "\"}";
}

bool read_tried(const std::string& line, const std::string& key, Tried& t) {
    std::string of;
    t = Tried{};
    if (line.empty() || line.back() != '}' || !field(line, "key", of) || of != key) return false;
    if (!field(line, "step", t.step) || !field(line, "form", t.form) || !field(line, "state", t.state) || !field(line, "why", t.why)) return false;
    field(line, "refused", t.refused);
    t.saved = number(line, "saved"), t.spread = number(line, "spread"), t.base_ms = number(line, "base_ms"), t.beats = number(line, "beats") > 0.0;
    t.groups = uint32_t(number(line, "groups")), t.waits = uint32_t(number(line, "waits")), t.launches = uint32_t(number(line, "launches"));
    return true;
}

// ------------------------------------------------------------------------------------------------ the ranker

// A change counts for all steps and once more for its own step.
std::vector<std::string> Ranker::marks(const std::string& step, const Form& f) {
    std::vector<std::string> out;
    for (const std::string& c : f) out.push_back(c), out.push_back(step + "|" + c), out.push_back(words(c).front());
    return out;
}

void Ranker::fit(const std::vector<const Tried*>& rows) {
    std::map<std::string, size_t>    index;
    std::vector<std::vector<size_t>> at;
    std::vector<double>              want;
    for (const Tried* t : rows) {
        at.emplace_back();
        for (const std::string& m : marks(t->step, form_from(t->form))) at.back().push_back(index.try_emplace(m, index.size()).first->second);
        want.push_back(wrong(*t) ? kBadPart : std::max(t->part(), -10.0));
    }
    // Conjugate directions on (X'X + pull) w = X'y: the table is small and the marks are few a row.
    const size_t        n = index.size();
    std::vector<double> w(n, 0.0), r(n, 0.0), d, q(n);
    for (size_t i = 0u; i < at.size(); ++i) for (const size_t m : at[i]) r[m] += want[i];
    d          = r;
    double len = 0.0;
    for (const double x : r) len += x * x;
    for (size_t turn = 0u; turn < 2u * n && len > 1e-9; ++turn) {
        for (size_t m = 0u; m < n; ++m) q[m] = kPull * d[m];
        for (const auto& row : at) {
            double s = 0.0;
            for (const size_t m : row) s += d[m];
            for (const size_t m : row) q[m] += s;
        }
        double dq = 0.0, now = 0.0;
        for (size_t m = 0u; m < n; ++m) dq += d[m] * q[m];
        const double step = len / dq;
        for (size_t m = 0u; m < n; ++m) w[m] += step * d[m], r[m] -= step * q[m], now += r[m] * r[m];
        for (size_t m = 0u; m < n; ++m) d[m] = r[m] + now / len * d[m];
        len = now;
    }
    weight_.clear();
    for (const auto& [mark, i] : index) weight_[mark] = w[i];
}

double Ranker::guess(const std::string& step, const Form& f) const {
    double sum = 0.0;
    for (const std::string& m : marks(step, f)) {
        const auto it = weight_.find(m);
        sum += it == weight_.end() ? 0.0 : it->second;
    }
    return sum;
}

// ------------------------------------------------------------------------------------------------ the search

void Search::open(const std::string& step, const Facts& facts, const std::vector<std::string>& known) {
    Step& s   = steps_[step];
    s.changes = changes_of(facts);
    s.first   = first_stacks(s.changes, known);
    for (const Tried& t : std::vector<Tried>(rows_)) if (t.step == step) judge_change(t);
}

bool Search::fresh(const std::string& step, const Form& f) const {
    const auto it = steps_.find(step);
    const auto was = at_.find(step + " " + form_text(f));
    return !f.empty() && (was == at_.end() || rows_[was->second].state == "trying") &&
           std::none_of(f.begin(), f.end(), [&](const std::string& c) { return it->second.out.count(c) != 0u; });
}

std::vector<const Tried*> Search::best(const std::string& step, size_t n) const {
    std::vector<const Tried*> out;
    for (const Tried& t : rows_) if (t.step == step && t.counts()) out.push_back(&t);
    std::stable_sort(out.begin(), out.end(), [](const Tried* a, const Tried* b) { return a->part() > b->part(); });
    if (out.size() > n) out.resize(n);
    return out;
}

Form Search::one_idea(const Step& s, const std::vector<Form>& parents, const std::vector<Form>& others) {
    std::uniform_real_distribution<double> part(0.0, 1.0);
    // The better a stack, the more often it is the one to go on from.
    const size_t at = std::min(parents.size() - 1u, static_cast<size_t>(part(dice_) * part(dice_) * double(parents.size())));
    Form         f  = parents[at];
    const double do_what = part(dice_);
    if (do_what < 0.15 && f.size() > 1u) return f.erase(std::next(f.begin(), dice_() % f.size())), f;
    if (do_what < 0.3 && !others.empty()) {
        for (const std::string& c : others[dice_() % others.size()]) f = with_change(f, c);
        return f;
    }
    const uint32_t more = 1u + (dice_() % 3u == 0u ? 1u : 0u);
    for (uint32_t i = 0u; i < more; ++i) f = with_change(f, s.changes[dice_() % s.changes.size()]);
    return f;
}

// New stacks from the best ones of this step, and from the best ones of the other steps.
std::vector<Form> Search::ideas(const std::string& step, const Step& s) {
    std::vector<Form> parents, others, out;
    for (const Tried* t : best(step, keep_)) parents.push_back(form_from(t->form));
    if (parents.size() < 2u) parents.push_back({});
    others = parents;
    for (const auto& [name, other] : steps_) {
        if (name == step) continue;
        for (const Tried* t : best(name, 2u)) {
            Form f;
            for (const std::string& c : form_from(t->form)) if (std::find(s.changes.begin(), s.changes.end(), c) != s.changes.end()) f = with_change(f, c);
            others.push_back(f);
            if (fresh(step, f)) out.push_back(f);
        }
    }
    for (size_t i = 0u; i < 20u * kIdeas && out.size() < kIdeas; ++i) {
        const Form f = one_idea(s, parents, others);
        if (fresh(step, f) && std::find(out.begin(), out.end(), f) == out.end()) out.push_back(f);
    }
    return out;
}

bool Search::next(const std::string& step, Form& out) {
    const auto it = steps_.find(step);
    if (it == steps_.end()) return false;
    for (const Form& f : it->second.first) if (fresh(step, f)) return out = f, true;
    const std::vector<Form> all = ideas(step, it->second);
    if (all.empty()) return false;
    if (std::uniform_real_distribution<double>(0.0, 1.0)(dice_) < kStranger) return out = all[dice_() % all.size()], true;
    out = *std::max_element(all.begin(), all.end(), [&](const Form& a, const Form& b) { return ranker_.guess(step, a) < ranker_.guess(step, b); });
    return true;
}

// A change goes out when a stack that was good without it is refused or wrong with it.
void Search::judge_change(const Tried& t) {
    const auto it = steps_.find(t.step);
    if (it == steps_.end() || !wrong(t)) return;
    const Form f = form_from(t.form);
    for (const std::string& c : f) {
        Form less = f;
        less.erase(c);
        const auto was = at_.find(t.step + " " + form_text(less));
        if (less.empty() || (was != at_.end() && !wrong(rows_[was->second]))) it->second.out.insert(c);
    }
}

void Search::learn(const Tried& t) {
    const auto [it, fresh] = at_.try_emplace(t.step + " " + form_text(form_from(t.form)), rows_.size());
    const bool twice       = !fresh && t.state == "trying" && rows_[it->second].state == "trying";
    if (fresh) rows_.push_back(t);
    else rows_[it->second] = t;
    if (twice) rows_[it->second].state = "hung";
    if (t.state == "trying") return;
    judge_change(t);
    if (++since_fit_ % kFitEach != 0u) return;
    std::vector<const Tried*> rows;
    for (const Tried& r : rows_) if (r.state != "trying") rows.push_back(&r);
    ranker_.fit(rows);
}

std::string Search::report() const {
    struct Sum {
        uint32_t                        tried = 0u, refused = 0u, wrong = 0u;
        std::vector<double>             gave;
        std::map<std::string, uint32_t> why;
    };
    std::map<std::pair<std::string, std::string>, Sum> all;  // by step and change
    for (const Tried& t : rows_) {
        const Form f = form_from(t.form);
        for (const std::string& c : f) {
            Form less = f;
            less.erase(c);
            Sum&       s   = all[{t.step, c}];
            const auto was = at_.find(t.step + " " + form_text(less));
            ++s.tried;
            if (less.empty() && !wrong(t)) s.gave.push_back(t.saved);
            if (was != at_.end() && !wrong(t) && !wrong(rows_[was->second])) s.gave.push_back(t.saved - rows_[was->second].saved);
            if (!wrong(t) || !(less.empty() || (was != at_.end() && !wrong(rows_[was->second])))) continue;
            (t.state == "illegal" ? s.refused : s.wrong) += 1u, ++s.why[t.why.substr(0u, 90u)];
        }
    }
    std::string out = "| step | change | stacks | gave ms, middle | of pairs | refused | other bytes | why |\n|---|---|---|---|---|---|---|---|\n";
    for (const auto& [at, s] : all) {
        char line[160];
        std::snprintf(line, sizeof(line), " | %u | %.3f | %zu | %u | %u | ", s.tried, middle(s.gave), s.gave.size(), s.refused, s.wrong);
        out += "| " + at.first + " | " + at.second + line + (s.why.empty() ? "" : s.why.begin()->first) + " |\n";
    }
    return out;
}

std::string Search::refusals() const {
    std::map<std::string, uint64_t> all;
    for (const Tried& t : rows_) {
        for (size_t at = 0u; at < t.refused.size();) {
            const size_t end = std::min(t.refused.find("; ", at), t.refused.size()), eq = t.refused.rfind('=', end);
            if (eq != std::string::npos && eq > at) all[t.step + " | " + t.refused.substr(at, eq - at)] += std::strtoull(t.refused.c_str() + eq + 1u, nullptr, 10);
            at = end + 2u;
        }
    }
    std::vector<std::pair<uint64_t, std::string>> most;
    for (const auto& [what, n] : all) most.emplace_back(n, what);
    std::sort(most.rbegin(), most.rend());
    std::string out = "| step | rule and why | launches left as they were, all stacks |\n|---|---|---|\n";
    for (const auto& [n, what] : most) out += "| " + what + " | " + std::to_string(n) + " |\n";
    return out;
}

}  // namespace banz::core::player
