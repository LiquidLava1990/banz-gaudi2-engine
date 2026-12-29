// SPDX-License-Identifier: Apache-2.0
#include "banz/core/player/variant.hpp"

#include "banz/core/decoder/decoder_joins.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <sstream>

namespace banz::core::player {
namespace {

using Words = std::vector<std::string>;

bool number_of(const std::string& text, uint32_t& out) {
    if (text.empty() || text.size() > 7u || text.find_first_not_of("0123456789") != std::string::npos) return false;
    return (out = static_cast<uint32_t>(std::stoul(text))) > 0u;
}

bool one_of(const std::string& word, std::initializer_list<const char*> all) {
    return std::any_of(all.begin(), all.end(), [&](const char* a) { return word == a; });
}

bool read_box(const Words& w, Variant& v) {
    v.up = w[3] == "double";
    return (w[2] == "0" || (number_of(w[2], v.dim) && v.dim < 5u)) && one_of(w[3], {"half", "double"});
}

// "2" or "2:1": parts, and the grid dimension.
bool read_split(const Words& w, Variant& v) {
    const size_t colon = w[2].find(':');
    v.dim              = 5u;
    if (colon != std::string::npos) {
        if (w[2].size() != colon + 2u || w[2][colon + 1u] < '0' || w[2][colon + 1u] > '4') return false;
        v.dim = static_cast<uint32_t>(w[2][colon + 1u] - '0');
    }
    return number_of(w[2].substr(0u, colon), v.number) && v.number >= 2u && v.number <= 16u;
}

struct Form {
    Kind   kind;
    size_t words;
    bool (*read)(const Words&, Variant&);
};

const std::map<std::string, Form>& forms() {
    static const auto any = [](const Words&, Variant&) { return true; };
    static const auto number = [](const Words& w, Variant& v) { return number_of(w[1], v.number); };
    static const std::map<std::string, Form> all{
        {"same", {Kind::kSame, 1u, any}},
        {"kernel", {Kind::kKernel, 3u, [](const Words& w, Variant& v) { return v.to = w[2], true; }}},
        {"box", {Kind::kBox, 4u, read_box}},
        {"order", {Kind::kOrder, 2u, [](const Words& w, Variant&) { return one_of(w[1], {"plain", "levels", "deps", "tight", "path"}); }}},
        {"submit", {Kind::kSubmit, 2u, number}},
        {"stream", {Kind::kStream, 2u, [](const Words& w, Variant&) { return one_of(w[1], {"whole", "b2b", "start0"}); }}},
        {"cut", {Kind::kCut, 2u, [](const Words& w, Variant&) {
             decoder::MatrixCut c;
             return w[1] != "0" && decoder::matrix_cut_from(w[1], c, nullptr);
         }}},
        {"tile", {Kind::kTile, 2u, number}},
        {"move", {Kind::kMove, 2u, any}},
        {"drop", {Kind::kDrop, 2u, any}},
        {"room", {Kind::kRoom, 2u, [](const Words& w, Variant& v) { return number_of(w[1], v.number) && v.number >= 2u; }}},
        {"split", {Kind::kSplit, 3u, read_split}},
        {"late", {Kind::kLate, 2u, any}},
        {"waits", {Kind::kWaits, 2u, any}},
        {"join", {Kind::kJoin, 2u, [](const Words& w, Variant&) { return w[1] == "matrix"; }}},
        {"file", {Kind::kFile, 2u, any}},
    };
    return all;
}

void add(std::vector<Variant>& to, const std::string& line) {
    Variant v;
    if (parse_variant(line, v, nullptr)) to.push_back(std::move(v));
}

// Cuts that part the step's products differently: a cut that takes the same ones as an earlier one adds nothing.
std::vector<Variant> cuts(const Facts& f) {
    std::vector<Variant>            out;
    std::set<std::vector<uint32_t>> seen{std::vector<uint32_t>(f.products.size(), 0u)};
    for (const uint32_t outputs : {4096u, 6656u, 9984u, 2048u, 13312u, 3328u, 1024u}) {
        for (const uint32_t least : {decoder::kLeastPieceBytes, 1u}) {
            const decoder::MatrixCut c{f.rows, outputs, least};
            std::vector<uint32_t>    takes;
            for (const ge::MmeShapeKey& k : f.products) takes.push_back(c.takes(k) ? outputs : 0u);
            if (!seen.insert(takes).second) continue;
            add(out, "cut " + std::to_string(f.rows) + ":" + std::to_string(outputs) + ":" + std::to_string(least));
        }
    }
    return out;
}

}  // namespace

std::vector<const Variant*> parts_of(const Variant& v) {
    std::vector<const Variant*> out;
    if (v.kind != Kind::kStack) out.push_back(&v);
    for (const Variant& p : v.parts) out.push_back(&p);
    return out;
}

namespace {

bool parse_stack(const std::string& line, Variant& out, std::string* err) {
    out = Variant{Kind::kStack, "", "", "", 0u, false, 0u, {}};
    for (size_t at = 0u; at <= line.size();) {
        const size_t end = std::min(line.find(" + ", at), line.size());
        Variant      part;
        if (!parse_variant(line.substr(at, end - at), part, err)) return false;
        out.text += (out.text.empty() ? "" : " + ") + part.text;
        out.parts.push_back(std::move(part));
        at = end + 3u;
    }
    return true;
}

}  // namespace

bool parse_variant(const std::string& line, Variant& out, std::string* err) {
    if (line.find(" + ") != std::string::npos) return parse_stack(line, out, err);
    std::istringstream in(line);
    Words              w;
    for (std::string word; in >> word;) w.push_back(word);
    out             = Variant{};
    const auto form = w.empty() ? forms().end() : forms().find(w[0]);
    if (form != forms().end() && w.size() == form->second.words) {
        out.kind = form->second.kind;
        out.what = w.size() > 1u ? w[1] : "";
        if (form->second.read(w, out)) {
            out.text.clear();
            for (const std::string& word : w) out.text += (out.text.empty() ? "" : " ") + word;
            return true;
        }
    }
    if (err != nullptr) *err = "step player: '" + line + "' is not a variant (core/player/variant.hpp)";
    return false;
}

bool parse_list(const std::string& text, std::vector<Variant>& out, std::string* err) {
    std::istringstream in(text);
    for (std::string line; std::getline(in, line);) {
        const size_t at = line.find_first_not_of(" \t\r");
        if (at == std::string::npos || line[at] == '#') continue;
        Variant v;
        if (!parse_variant(line, v, err)) return false;
        out.push_back(std::move(v));
    }
    return true;
}

std::vector<Variant> automatic_list(const Facts& f) {
    std::vector<std::vector<Variant>> kinds(6);
    for (const char* line : {"order plain", "stream b2b", "stream whole", "stream start0"}) add(kinds[0], line);
    if (f.whole_step) {
        for (const char* line : {"order levels", "order deps", "submit 80", "submit 160", "submit 320", "submit 1280"}) add(kinds[0], line);
    }
    for (const auto& [kernel, tag] : f.builds) add(kinds[1], "kernel " + kernel + " " + tag);
    kinds[2] = cuts(f);
    for (const std::string& b : f.buffers) add(kinds[3], "move " + b);
    for (uint32_t part = 1u; f.tiles && part < 8u; ++part) add(kinds[4], "tile " + std::to_string(f.sram_mib * part / 8u));
    for (const Facts::Box& b : f.boxes) {
        const std::string head = "box " + b.kernel + " " + std::to_string(b.dim);
        if (b.half) add(kinds[5], head + " half");
        if (b.twice) add(kinds[5], head + " double");
    }
    std::vector<Variant> out;
    add(out, "same");
    if (!f.first_kernel.empty()) add(out, "drop " + f.first_kernel);
    for (size_t i = 0u, left = 1u; left > 0u; ++i) {
        left = 0u;
        for (const auto& kind : kinds) {
            if (i < kind.size()) out.push_back(kind[i]);
            left += kind.size() > i + 1u ? 1u : 0u;
        }
    }
    add(out, "same");
    return out;
}

}  // namespace banz::core::player
