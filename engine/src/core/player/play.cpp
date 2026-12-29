// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/play.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>

namespace banz::core::player {
namespace {

double at_part(std::vector<double> v, double part) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const double at = part * static_cast<double>(v.size() - 1u);
    const size_t lo = static_cast<size_t>(at), hi = std::min(lo + 1u, v.size() - 1u);
    return v[lo] + (at - static_cast<double>(lo)) * (v[hi] - v[lo]);
}

template <typename... Args>
std::string text(const char* form, Args... args) {
    char line[512];
    std::snprintf(line, sizeof(line), form, args...);
    return line;
}

const Match& worse(const Match& a, const Match& b) {
    if (a.equal != b.equal) return a.equal ? b : a;
    return b.worst > a.worst || (b.worst == a.worst && b.bytes_off > a.bytes_off) ? b : a;
}

Verdict judged(const Match& m, double bar) {
    if (m.equal) return Verdict::kEqual;
    return bar > 0.0 && m.worst <= bar && m.moved == 0u ? Verdict::kClose : Verdict::kDiffers;
}

std::string how_off(const Match& m) {
    return text("logits off by at most %.4g, %u rows with another best word, %llu bytes of chat memory", m.worst, m.moved,
                static_cast<unsigned long long>(m.bytes_off));
}

bool check_once(const Bench& b, const Outputs& base, Match& out, std::string* err) {
    Outputs got;
    double  ms = 0.0;
    if (!b.dirty(err) || !b.run(true, ms, err) || !b.outputs(got, err)) return false;
    return out = compare(base, got), true;
}

bool loses(const Times& t) {
    const Score s = score(t);
    return s.saved < 0.0 && s.beats;
}

bool in_turns(const Bench& b, const Ask& ask, Times& t, std::string* err) {
    double ms = 0.0;
    if (!b.run(false, ms, err)) return false;  // the first run after a comparison is not timed
    for (uint32_t block = 0u; block < (ask.runs + 1u) / 2u; ++block) {
        if (ask.look > 0u && t.trial.size() >= ask.look && t.trial.size() < ask.look + 2u && loses(t)) break;
        for (const bool trial : {false, true, true, false}) {
            if (!b.run(trial, ms, err)) return false;
            (trial ? t.trial : t.base).push_back(ms);
        }
    }
    return true;
}

bool gains(const Row& r, double floor) {
    const bool taken = r.verdict == Verdict::kEqual || r.verdict == Verdict::kClose;
    return taken && r.variant.kind != Kind::kSame && r.score.beats && r.score.saved > floor;
}

}  // namespace

Match compare(const Outputs& base, const Outputs& got) {
    Match m;
    if (base.values.size() != got.values.size() || base.memory.size() != got.memory.size() || base.width != got.width) {
        return m.worst = std::numeric_limits<double>::infinity(), m;
    }
    for (size_t i = 0u; i < base.memory.size(); ++i) m.bytes_off += base.memory[i] != got.memory[i] ? 1u : 0u;
    if (base.values.empty() && m.bytes_off > 0u) m.worst = std::numeric_limits<double>::infinity();  // no bar without values
    const size_t bytes = base.values.size() * sizeof(float);
    m.equal = m.bytes_off == 0u && (bytes == 0u || std::memcmp(base.values.data(), got.values.data(), bytes) == 0);
    for (size_t row = 0u; base.width > 0u && row < base.values.size(); row += base.width) {
        const auto a = base.values.begin() + static_cast<std::ptrdiff_t>(row), b = got.values.begin() + static_cast<std::ptrdiff_t>(row);
        const auto n = static_cast<std::ptrdiff_t>(std::min<size_t>(base.width, base.values.size() - row));
        for (std::ptrdiff_t i = 0; i < n; ++i) {
            const double off = std::abs(double(a[i]) - b[i]);
            m.worst          = std::isfinite(off) ? std::max(m.worst, off) : std::numeric_limits<double>::infinity();
        }
        m.moved += std::max_element(a, a + n) - a != std::max_element(b, b + n) - b ? 1u : 0u;
    }
    return m;
}

Score score(const Times& t) {
    Score               s;
    std::vector<double> off;
    const size_t        blocks = std::min(t.base.size(), t.trial.size()) / 2u;
    for (size_t i = 0u; i < blocks; ++i) {
        off.push_back((t.base[2u * i] + t.base[2u * i + 1u] - t.trial[2u * i] - t.trial[2u * i + 1u]) / 2.0);
    }
    s.runs    = static_cast<uint32_t>(2u * blocks);
    s.base_ms = at_part(t.base, 0.5);
    s.ms      = at_part(t.trial, 0.5);
    s.saved   = at_part(off, 0.5);
    s.spread  = (at_part(off, 0.9) - at_part(off, 0.1)) / 2.0;
    const auto same_way = std::count_if(off.begin(), off.end(), [&](double d) { return s.saved > 0.0 ? d > 0.0 : d < 0.0; });
    s.beats = blocks > 0u && std::abs(s.saved) > s.spread && 10u * static_cast<size_t>(same_way) >= 9u * blocks;
    return s;
}

const char* verdict_name(Verdict v) noexcept {
    switch (v) {
        case Verdict::kEqual: return "equal";
        case Verdict::kClose: return "close";
        case Verdict::kDiffers: return "NOT EQUAL";
        case Verdict::kIllegal: return "illegal";
    }
    return "?";
}

bool play_one(const Bench& bench, const Variant& v, const Outputs& base, const Ask& ask, Row& out, std::string* err) {
    out.variant = v;
    if (!bench.build(v, out.why, err)) return false;
    if (!out.why.empty()) return out.verdict = Verdict::kIllegal, true;
    if (!check_once(bench, base, out.match, err)) return false;
    out.verdict = judged(out.match, ask.bar);
    if (out.verdict == Verdict::kDiffers) return out.why = how_off(out.match), true;
    Times t;
    Match again;
    if (!in_turns(bench, ask, t, err) || !check_once(bench, base, again, err)) return false;
    out.score   = score(t);
    out.match   = worse(out.match, again);
    out.verdict = judged(out.match, ask.bar);
    if (out.verdict != Verdict::kEqual) out.why = how_off(out.match);
    return true;
}

double noise_floor(const std::vector<Row>& rows, const std::string& step) {
    double floor = 0.0;
    for (const Row& r : rows) {
        if (r.step == step && r.variant.kind == Kind::kSame) floor = std::max(floor, std::abs(r.score.saved));
    }
    return floor;
}

bool controls_hold(const std::vector<Row>& rows, std::string& why) {
    std::set<std::string> steps, same, planted;
    for (const Row& r : rows) {
        steps.insert(r.step);
        if (r.variant.kind == Kind::kSame && r.verdict == Verdict::kEqual) same.insert(r.step);
        if (r.variant.kind == Kind::kDrop && r.verdict == Verdict::kDiffers) planted.insert(r.step);
        if (r.variant.kind == Kind::kSame && r.verdict != Verdict::kEqual) return why = r.step + ": the unchanged step differs from itself", false;
        if (r.variant.kind == Kind::kDrop && r.verdict != Verdict::kDiffers) return why = r.step + ": a planted fault was not called", false;
    }
    for (const std::string& s : steps) {
        if (same.count(s) == 0u || planted.count(s) == 0u) return why = s + ": no unchanged step or no planted fault was played", false;
    }
    return !steps.empty() || (why = "nothing was played", false);
}

std::string table(const std::vector<Row>& rows) {
    std::vector<const Row*> best, bad;
    size_t                  flat = 0u;
    for (const Row& r : rows) {
        if (r.verdict == Verdict::kIllegal || r.verdict == Verdict::kDiffers) bad.push_back(&r);
        else if (gains(r, noise_floor(rows, r.step))) best.push_back(&r);
        else ++flat;
    }
    std::stable_sort(best.begin(), best.end(), [](const Row* a, const Row* b) { return a->score.saved > b->score.saved; });
    std::string out = "| step | variant | ms saved | spread | base ms | variant ms | runs | results |\n|---|---|---|---|---|---|---|---|\n";
    for (const Row* r : best) {
        out += "| " + r->step + " | " + r->variant.text +
               text(" | %.3f | %.3f | %.3f | %.3f | %u | ", r->score.saved, r->score.spread, r->score.base_ms, r->score.ms, r->score.runs) +
               verdict_name(r->verdict) + (r->why.empty() ? "" : ": " + r->why) + " |\n";
    }
    out += text("%zu of %zu gain more than their spread and the noise floor; %zu make no difference or lose; not allowed:\n", best.size(),
                rows.size(), flat);
    for (const Row* r : bad) out += "- " + r->step + ", " + r->variant.text + ": " + verdict_name(r->verdict) + ", " + r->why + "\n";
    return out;
}

std::string json(const Row& r) {
    std::string why = r.why;
    std::replace(why.begin(), why.end(), '"', '\'');
    std::replace(why.begin(), why.end(), '\\', '/');
    return "{\"step\":\"" + r.step + "\",\"variant\":\"" + r.variant.text + "\",\"verdict\":\"" + verdict_name(r.verdict) + "\"" +
           text(",\"saved\":%.4f,\"spread\":%.4f,\"base_ms\":%.4f,\"ms\":%.4f,\"runs\":%u,\"beats\":%s", r.score.saved, r.score.spread,
                r.score.base_ms, r.score.ms, r.score.runs, r.score.beats ? "true" : "false") +
           ",\"why\":\"" + why + "\"}";
}

}  // namespace banz::core::player
