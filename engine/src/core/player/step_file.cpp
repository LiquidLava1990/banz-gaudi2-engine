// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/step_file.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>
#include <sstream>
#include <unordered_map>

namespace banz::core::player {
namespace {

std::string part_text(const Job& j, const Job& whole) {
    const auto &p = j.op.tpc, &w = whole.op.tpc;
    if (j.matrix() || (std::equal(p.base_cord, p.base_cord + 5, w.base_cord) && std::equal(p.grid_size, p.grid_size + 5, w.grid_size) &&
                       std::equal(p.box_size, p.box_size + 5, w.box_size))) return "whole";
    char at[200];
    std::snprintf(at, sizeof(at), "base %u,%u,%u,%u,%u grid %u,%u,%u,%u,%u box %u,%u,%u,%u,%u at %d", p.base_cord[0], p.base_cord[1], p.base_cord[2],
                  p.base_cord[3], p.base_cord[4], p.grid_size[0], p.grid_size[1], p.grid_size[2], p.grid_size[3], p.grid_size[4], p.box_size[0],
                  p.box_size[1], p.box_size[2], p.box_size[3], p.box_size[4], (j.op.flags & ge::kChainOpExplicitTpcStart) != 0u ? int(j.op.tpc_start_engine) : -1);
    return at;
}

uint64_t places_of(const ge::TpcLaunchParams& p) noexcept {
    uint64_t n = 1u;
    for (const uint32_t g : p.grid_size) n *= std::max(1u, g);
    return n;
}

bool inside(const ge::TpcLaunchParams& p, const ge::TpcLaunchParams& w) noexcept {
    for (uint32_t d = 0u; d < 5u; ++d)
        if (p.base_cord[d] < w.base_cord[d] || p.grid_size[d] == 0u || p.box_size[d] == 0u || p.base_cord[d] + p.grid_size[d] > w.base_cord[d] + w.grid_size[d]) return false;
    return true;
}
bool share_places(const ge::TpcLaunchParams& a, const ge::TpcLaunchParams& b) noexcept {
    for (uint32_t d = 0u; d < 5u; ++d)
        if (a.base_cord[d] >= b.base_cord[d] + b.grid_size[d] || b.base_cord[d] >= a.base_cord[d] + a.grid_size[d]) return false;
    return true;
}

bool read_part(const std::string& text, Job& j) {
    if (text == "whole") return true;
    auto& p  = j.op.tpc;
    int   at = -1;
    if (j.matrix() || std::sscanf(text.c_str(), "base %u,%u,%u,%u,%u grid %u,%u,%u,%u,%u box %u,%u,%u,%u,%u at %d", &p.base_cord[0], &p.base_cord[1],
                                  &p.base_cord[2], &p.base_cord[3], &p.base_cord[4], &p.grid_size[0], &p.grid_size[1], &p.grid_size[2], &p.grid_size[3],
                                  &p.grid_size[4], &p.box_size[0], &p.box_size[1], &p.box_size[2], &p.box_size[3], &p.box_size[4], &at) != 16 || at > 23) return false;
    if (at >= 0) j.op.flags |= ge::kChainOpExplicitTpcStart, j.op.tpc_start_engine = static_cast<uint8_t>(at);
    return true;
}

// The parts of each launch cover it, each place once. `more`: a launch without any part is none of the file's.
bool parts_fit(const StepPlan& plan, const std::vector<Job>& today, bool more, std::string& why) {
    std::vector<std::vector<const Job*>> parts(today.size());
    for (const Job& j : plan.jobs) parts[j.origin].push_back(&j);
    for (size_t o = 0u; o < today.size(); ++o) {
        if (more && parts[o].empty()) continue;
        uint64_t n = 0u;
        for (size_t i = 0u; i < parts[o].size(); ++i) {
            const auto& p = parts[o][i]->op.tpc;
            n += places_of(p);
            bool good = inside(p, today[o].op.tpc);
            for (size_t k = 0u; k < i; ++k) good = good && !share_places(p, parts[o][k]->op.tpc);
            if (!good) return why = "file: the parts of launch " + std::to_string(o) + " do not fit", false;
        }
        if (n != places_of(today[o].op.tpc)) return why = "file: launch " + std::to_string(o) + " of today's step is not all there", false;
    }
    return true;
}

bool launch_line(const std::string& rest, StepFile& f) {
    const size_t bar = rest.find(" | ");
    if (bar == std::string::npos || f.groups.empty()) return false;
    f.groups.back().push_back({rest.substr(0u, bar), rest.substr(bar + 3u)});
    return true;
}

bool group_line(std::istringstream& in, StepFile& f) {
    std::vector<uint32_t> after;
    for (uint32_t g = 0u; in >> g;) {
        if (g >= f.groups.size() || (!after.empty() && g <= after.back())) return false;
        after.push_back(g);
    }
    f.after.push_back(std::move(after)), f.groups.emplace_back();
    return in.eof();
}

bool place_line(std::istringstream& in, StepFile& f) {
    FilePlace   p;
    std::string where;
    if (!(in >> p.buffer >> where >> p.offset) || (where != "room" && where != "chip")) return false;
    p.chip = where == "chip";
    f.places.push_back(p);
    return true;
}

}  // namespace

bool read_step_file(const std::string& text, StepFile& out, std::string* err) {
    out = StepFile{};
    std::istringstream all(text);
    size_t             number = 0u, launches = 0u, ends = 0u;
    for (std::string line; std::getline(all, line);) {
        ++number;
        std::istringstream in(line);
        std::string        word;
        in >> word;
        const std::string rest = line.size() > word.size() ? line.substr(word.size() + 1u) : "";
        bool              ok   = ends == 0u && (number == 1u) == (word == "foundry");
        if (word == "foundry") ok = ok && rest == "1";
        else if (word == "says") out.says = rest;
        else if (word == "record") out.record = rest;
        else if (word == "place") ok = ok && place_line(in, out);
        else if (word == "group") ok = ok && group_line(in, out);
        else if (word == "job") ok = ok && launch_line(rest, out), ++launches;
        else if (word == "end") ok = ok && rest == std::to_string(launches), ++ends;
        else ok = false;
        if (!ok) return *err = "step file, line " + std::to_string(number) + ": " + line.substr(0u, 120u), false;
    }
    return (ends == 1u && launches > 0u) || (*err = "step file: it stops before its end", false);
}

std::string step_file_text(const StepFile& f) {
    std::string out = "foundry 1\nsays " + f.says + "\nrecord " + f.record + "\n";
    size_t      n   = 0u;
    for (const FilePlace& p : f.places) out += "place " + p.buffer + (p.chip ? " chip " : " room ") + std::to_string(p.offset) + "\n";
    for (size_t g = 0u; g < f.groups.size(); ++g) {
        out += "group";
        for (const uint32_t a : f.after[g]) out += " " + std::to_string(a);
        out += "\n";
        for (const StepFile::Line& l : f.groups[g]) out += "job " + l.part + " | " + l.launch + "\n", ++n;
    }
    return out + "end " + std::to_string(n) + "\n";
}

bool lines_of_plan(const StepPlan& plan, const std::vector<Job>& today, const Kernels& kernels, const PlaceNames& places, StepFile& out,
                   std::string& why) {
    std::vector<std::string> texts(today.size());
    for (size_t i = 0u; i < today.size(); ++i) if (!launch_text(today[i].op, kernels, places, texts[i])) return why = "file: " + texts[i], false;
    out.after.clear(), out.groups.clear();
    for (const PlanGroup& g : plan.groups) {
        out.after.push_back(g.after), out.groups.emplace_back();
        for (const uint32_t j : g.jobs) out.groups.back().push_back({part_text(plan.jobs[j], today[plan.jobs[j].origin]), texts[plan.jobs[j].origin]});
    }
    return true;
}

namespace {

// A launch's text in two: `work`, the kernel, its places, its weights and chat memory and the size of every operand, and `ways`, the
// scalars and the places on chip. Left out is what the server chose (how many tokens the chat memory, its page tables and the rope table
// hold) and the name of a buffer of the step: buffers in turns share memory, and which one gives a place its name differs with the plan.
struct Work {
    std::string              work;
    std::vector<std::string> ways;
};

Work work_of(const std::string& text) {
    std::istringstream words(text);
    Work               out;
    std::string        word;
    bool               scalars = false, operands = false;
    const bool         product = text.rfind("matrix ", 0u) == 0u;
    uint32_t           operand = 0u;
    while (words >> word) {
        const size_t open = word.find('['), dot = word.find('.');
        const auto   is   = [&](const char* what) { return word.find(what) != std::string::npos; };
        if (word == ":") scalars = false, operands = true;
        else if (operands && product && ++operand != 2u) {  // the buffers of a matrix product; its weights are the second
            out.ways.push_back(word);
            continue;
        }
        if (scalars || word.rfind("chip+", 0u) == 0u) out.ways.push_back(word);
        if (word == "srf") scalars = true;
        if (scalars) continue;
        if (operands && open != std::string::npos && !is("|")) {
            const bool pool = is(".kv_k[") || is(".kv_v["), pages = is("side.window_tables") || is("side.full_tables");
            if (pool || pages) word = word.substr(0u, std::min(open, word.find('+')));
            else if (word.rfind("rope", 0u) == 0u && dot == std::string::npos && !is("+")) word = "rope";
            else word = word.substr(open);
        }
        out.work += (out.work.empty() ? "" : " ") + word;
    }
    return out;
}

struct OwnLaunch {
    uint32_t                 at   = 0u;
    uint64_t                 left = 0u;  // places no line has taken yet
    std::vector<std::string> ways;
    std::set<std::string>    parts;
};
using LaunchesOf = std::unordered_map<std::string, std::vector<OwnLaunch>>;

// Of launches of the same work that can still give `part` the one with the most scalars and places on chip in common, the first of equals.
OwnLaunch* most_like(std::vector<OwnLaunch>& all, const std::vector<std::string>& ways, const std::string& part) {
    OwnLaunch* best = nullptr;
    size_t     most = 0u;
    for (OwnLaunch& o : all) {
        if (o.left == 0u || o.parts.count(part) != 0u) continue;
        size_t same = 1u;
        for (size_t i = 0u; i < std::min(ways.size(), o.ways.size()); ++i) same += ways[i] == o.ways[i] ? 1u : 0u;
        if (same > most) most = same, best = &o;
    }
    return best;
}

bool own_launches(const std::vector<Job>& today, const Kernels& kernels, const PlaceNames& places, bool all, LaunchesOf& out, std::string& why) {
    for (uint32_t i = 0u; i < today.size(); ++i) {
        std::string text;
        if (launch_text(today[i].op, kernels, places, text)) {
            Work w = work_of(text);
            out[w.work].push_back({i, places_of(today[i].op.tpc), std::move(w.ways), {}});
        } else if (all) return why = "file: " + text, false;
    }
    return true;
}

// The launch a file asks for in vain, beside the step's own that is most like it.
std::string no_launch(const std::string& asked, const LaunchesOf& own) {
    std::string like;
    size_t      most = 0u;
    for (const auto& [text, left] : own) {
        const size_t n = size_t(std::mismatch(asked.begin(), asked.end(), text.begin(), text.end()).first - asked.begin());
        if (n > most && std::any_of(left.begin(), left.end(), [](const OwnLaunch& o) { return o.left != 0u; })) most = n, like = text;
    }
    return "file: this step has no launch '" + asked.substr(0u, 200u) + "'" + (like.empty() ? "" : ", but '" + like.substr(0u, 200u) + "'");
}

// The launches of today that are none of the file's go in between.
bool add_others(StepPlan& plan, const std::vector<Job>& today, uint32_t& more, std::string& why) {
    std::vector<bool> there(today.size(), false);
    for (const Job& j : plan.jobs) there[j.origin] = true;
    more = 0u;
    for (size_t i = 0u; i < today.size(); ++i) {
        if (there[i]) continue;
        if (!add_launch(plan, today[i], why)) return false;
        ++more;
    }
    return true;
}

}  // namespace

bool plan_of_lines(const StepFile& f, const std::vector<Job>& today, const Kernels& kernels, const PlaceNames& places, StepPlan& out,
                   std::string& why, uint32_t* more) {
    LaunchesOf at;
    if (!own_launches(today, kernels, places, more == nullptr, at, why)) return false;
    out = StepPlan{};
    for (size_t g = 0u; g < f.groups.size(); ++g) {
        out.groups.push_back({{}, f.after[g]});
        for (const StepFile::Line& l : f.groups[g]) {
            const Work w    = work_of(l.launch);
            const auto it   = at.find(w.work);
            OwnLaunch* from = it == at.end() ? nullptr : most_like(it->second, w.ways, l.part);
            if (from == nullptr) return why = no_launch(w.work, at), false;
            Job j = today[from->at];
            if (!read_part(l.part, j)) return why = "file: part '" + l.part + "'", false;
            from->left -= std::min(from->left, places_of(j.op.tpc)), from->parts.insert(l.part);
            find_areas(j, kernels);
            out.groups.back().jobs.push_back(static_cast<uint32_t>(out.jobs.size()));
            out.jobs.push_back(std::move(j));
        }
    }
    return parts_fit(out, today, more != nullptr, why) && (more == nullptr || add_others(out, today, *more, why));
}

}  // namespace banz::core::player
