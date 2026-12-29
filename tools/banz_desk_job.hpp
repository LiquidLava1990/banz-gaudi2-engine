// SPDX-License-Identifier: Apache-2.0
#pragma once
// What the timing desk (banz_desk.cpp) and its folder say to each other: a job is a text file of "name=value" lines in
// <folder>/in, a result one JSON line at the end of <folder>/results.jsonl. The job being tried stands in <folder>/trying,
// so that a form that took the whole process with it is known afterwards.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace banz::desk {

namespace fs = std::filesystem;

inline std::vector<std::string> split(const std::string& s, char at) {
    std::vector<std::string> out;
    std::istringstream       in(s);
    for (std::string one; std::getline(in, one, at);) out.push_back(one);
    return out;
}

struct Job {
    std::map<std::string, std::string> all;

    std::string text(const std::string& name, const std::string& other = "") const {
        const auto it = all.find(name);
        return it == all.end() ? other : it->second;
    }
    double number(const std::string& name, double other) const {
        const auto it = all.find(name);
        return it == all.end() ? other : std::strtod(it->second.c_str(), nullptr);
    }
    // Every line but the form's own: jobs of one method share it.
    std::string method() const {
        std::string s;
        for (const auto& [k, v] : all)
            if (k != "id" && k != "form" && k != "plant" && k != "list") s += k + "=" + v + "\n";
        return s;
    }
    // The values of the names that begin with `head`, by the rest of the name.
    std::map<std::string, std::string> part(const std::string& head) const {
        std::map<std::string, std::string> out;
        for (const auto& [k, v] : all)
            if (k.starts_with(head)) out[k.substr(head.size())] = v;
        return out;
    }
};

inline Job read_job(std::istream& in) {
    Job j;
    for (std::string line; std::getline(in, line);)
        if (const size_t eq = line.find('='); eq != std::string::npos && line[0] != '#') j.all[line.substr(0u, eq)] = line.substr(eq + 1u);
    return j;
}

// "a=1,b=2" as a job of its own.
inline Job read_form(const std::string& text) {
    std::string lines = text;
    std::replace(lines.begin(), lines.end(), ',', '\n');
    std::istringstream in(lines);
    return read_job(in);
}

inline std::string quoted(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        out += static_cast<unsigned char>(c) < 32u ? ' ' : c;
    }
    return out + "\"";
}

struct Result {
    std::string id, state, why;  // state: timed, dry, refused, no verdict, hung; no method: its own lines do not work, nothing is said of the form
    double      ms = 0.0, ms10 = 0.0, ms90 = 0.0, control = 0.0, order_ms = 0.0, plan_ms = 0.0, stored_mib = 0.0, worst = -1.0, seconds = 0.0;
    size_t      runs = 0u, launches = 0u;

    std::string line() const {
        std::ostringstream s;
        s << "{\"id\":" << quoted(id) << ",\"state\":" << quoted(state) << ",\"why\":" << quoted(why) << ",\"ms\":" << ms << ",\"ms10\":" << ms10 << ",\"ms90\":" << ms90 << ",\"runs\":" << runs
          << ",\"control\":" << control << ",\"order_ms\":" << order_ms << ",\"plan_ms\":" << plan_ms << ",\"stored_mib\":" << stored_mib << ",\"launches\":" << launches << ",\"worst\":" << worst
          << ",\"seconds\":" << seconds << "}";
        return s.str();
    }
};

class Folder {
public:
    explicit Folder(fs::path at) : at_(std::move(at)) { fs::create_directories(at_ / "in"); }

    bool asked_to_close() const { return fs::exists(at_ / "CLOSE"); }

    // The first job by name, taken out of the folder; false when there is none.
    bool next(Job& job) const {
        std::vector<fs::path> all;
        for (const auto& e : fs::directory_iterator(at_ / "in"))
            if (e.path().extension() == ".job") all.push_back(e.path());
        if (all.empty()) return false;
        const fs::path first = *std::min_element(all.begin(), all.end());
        std::ifstream  in(first);
        job           = read_job(in);
        job.all["id"] = first.stem().string();
        fs::rename(first, at_ / "trying");
        return true;
    }
    void answer(const Result& r) const {
        std::ofstream(at_ / "results.jsonl", std::ios::app) << r.line() + "\n" << std::flush;
        fs::remove(at_ / "trying");
    }

private:
    fs::path at_;
};

}  // namespace banz::desk
