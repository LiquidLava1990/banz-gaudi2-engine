// Core engine spec (engine_spec.hpp): the engine's flags, layouts by name, the spec's facts and the layout rules.
#include "banz/core/engine_spec.hpp"

#include "banz/layer_graph.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>

namespace banz::core {

namespace {

bool refuse(std::string* err, std::string why) {
    if (err != nullptr) *err = std::move(why);
    return false;
}

bool parse_count(const std::string& name, const std::string& v, uint32_t& out, std::string* err) {
    char*               end = nullptr;
    const unsigned long x   = std::strtoul(v.c_str(), &end, 10);
    if (v.empty() || *end != '\0' || x == 0ul || x > 0xFFFFul) return refuse(err, name + " takes a card count, not " + v);
    out = uint32_t(x);
    return true;
}

// One engine flag with its value into `out`; false when `name` is not one (or its value is bad: `err` set).
bool take_engine_flag(const std::string& name, const std::string& v, EngineArgs& out, bool& is_engine,
                      std::string* err) {
    is_engine = name == "--layout" || name == "--ep" || name == "--firmware-dir" || name == "--firmware-manifest";
    if (name == "--layout") out.layout = v;
    if (name == "--firmware-dir") out.firmware_dir = v;
    if (name == "--firmware-manifest") out.firmware_manifest = v;
    if (name == "--model-spec") out.spec_path = v;
    if (name == "--ep") return parse_count(name, v, out.ep, err);
    if (name == "--tp") return parse_count(name, v, out.tp, err);
    return true;
}

std::string join_worlds(const std::vector<uint32_t>& worlds) {
    std::string out;
    for (const uint32_t w : worlds) out += (out.empty() ? "" : ",") + std::to_string(w);
    return out;
}

}  // namespace

bool parse_engine_args(const std::vector<std::string>& args, EngineArgs& out, std::string* err) {
    out = EngineArgs{};
    for (size_t i = 0; i < args.size(); ++i) {
        const std::string& a       = args[i];
        const bool         valued  = a == "--model-spec" || a == "--layout" || a == "--ep" || a == "--tp" ||
                                     a == "--firmware-dir" || a == "--firmware-manifest";
        if (!valued) {
            out.rest.push_back(a);
            continue;
        }
        if (i + 1 >= args.size()) return refuse(err, a + " needs a value");
        bool is_engine = false;
        if (!take_engine_flag(a, args[i + 1], out, is_engine, err)) return false;
        if (!is_engine) out.rest.insert(out.rest.end(), {a, args[i + 1]});
        ++i;
    }
    return !out.spec_path.empty() || refuse(err, "banz_engine needs --model-spec FILE");
}

bool parse_layout(const std::string& text, LayoutKey& out, std::string* err) {
    std::string up = text;
    std::transform(up.begin(), up.end(), up.begin(), [](unsigned char c) { return char(std::toupper(c)); });
    const bool tp = up.rfind("TP", 0) == 0u, ep = up.rfind("EP", 0) == 0u;
    const std::string digits = up.size() > 2u ? up.substr(2) : std::string();
    const bool all_digits = !digits.empty() && std::all_of(digits.begin(), digits.end(), ::isdigit);
    if ((!tp && !ep) || !all_digits || digits.size() > 5u) {
        return refuse(err, "layout '" + text + "' is not TP<cards> or EP<cards> (TP1, TP2, TP4, TP8, EP4, EP8, ...)");
    }
    const uint32_t world = uint32_t(std::stoul(digits));
    if (world == 0u || (ep && world < 2u)) return refuse(err, "layout " + text + ": TP needs 1 card or more, EP 2 or more");
    out = LayoutKey{ep ? LayoutKind::kExpert : LayoutKind::kTensor, world};
    return true;
}

SpecFacts spec_facts(const ge::ModelGraphSpec& spec) {
    SpecFacts f;
    f.model_id         = spec.model_id;
    f.family           = spec.family;
    f.supported_worlds = spec.sharding.supported_tp;
    f.default_world    = spec.sharding.default_tp == 0u ? 1u : spec.sharding.default_tp;
    f.experts_whole    = spec.sharding.ep_mode.rfind("ep_", 0) == 0u;
    return f;
}

bool load_spec_facts(const std::string& path, SpecFacts& out, std::string* err) {
    ge::ModelGraphSpec spec{};
    std::string        why;
    if (!ge::ModelGraphSpec::load_file(path, spec, &why)) return refuse(err, "model spec " + path + ": " + why);
    out = spec_facts(spec);
    return !out.family.empty() || refuse(err, "model spec " + path + " names no family");
}

bool resolve_layout(const SpecFacts& spec, const EngineArgs& args, LayoutKey& out, std::string* err) {
    if (!args.layout.empty()) {
        if (!parse_layout(args.layout, out, err)) return false;
    } else if (args.ep != 0u) {
        out = LayoutKey{LayoutKind::kExpert, args.ep};
        if (args.ep < 2u) return refuse(err, "--ep needs 2 cards or more");
    } else {
        const uint32_t world = args.tp != 0u ? args.tp : spec.default_world;
        out = LayoutKey{spec.experts_whole && world >= 2u ? LayoutKind::kExpert : LayoutKind::kTensor, world};
    }
    if (args.tp != 0u && args.tp != out.world) {
        return refuse(err, "--tp " + std::to_string(args.tp) + " disagrees with layout " + layout_name(out));
    }
    if (args.ep != 0u && args.ep != out.world) {
        return refuse(err, "--ep " + std::to_string(args.ep) + " disagrees with layout " + layout_name(out));
    }
    const auto& w = spec.supported_worlds;
    if (!w.empty() && std::find(w.begin(), w.end(), out.world) == w.end()) {
        return refuse(err, "spec " + spec.model_id + " supports worlds " + join_worlds(w) + ", not " + layout_name(out));
    }
    return true;
}

}  // namespace banz::core
