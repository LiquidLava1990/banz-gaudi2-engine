// An engine's switches as rows: name, field, range. One table gives setting by name, setting from the environment and
// the printed line, so a new switch is one row. `L` is the engine's struct of plain fields. Header only, no switch.
#pragma once

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <variant>

namespace banz::core {

enum class SwitchUse : uint8_t { Both, ShowOnly, SetOnly };

template <typename L>
struct SwitchRow {
    using Field = std::variant<bool L::*, uint32_t L::*, float L::*, std::string L::*, bool (L::*)() const noexcept,
                               std::string (*)(const L&)>;
    std::string_view name;
    Field            field;                        // the last two kinds are read only
    double           lo = 0.0, hi = 4294967295.0;  // numbers
    const char*      words = "";                   // numbers: said when out of range; text: the values taken, "off|on"
    SwitchUse        use = SwitchUse::Both;
    bool             zero_ok = false;              // numbers: 0 is taken below lo too
    bool L::*        gate = nullptr;               // on only while this one is on
    bool L::*        also = nullptr;               // on turns this one on too
    uint32_t         least = 0u;                   // a smaller number is raised to this one

    static SwitchRow show(std::string_view name, Field field) { SwitchRow r{name, field}; r.use = SwitchUse::ShowOnly; return r; }
    static SwitchRow set_only(std::string_view name, Field field, uint32_t least = 0u) { SwitchRow r{name, field}; r.use = SwitchUse::SetOnly; r.least = least; return r; }
    static SwitchRow gated(std::string_view name, bool L::* field, bool L::* gate, bool L::* also = nullptr) { SwitchRow r{name, field}; r.gate = gate; r.also = also; return r; }
};

inline bool parse_switch_bool(std::string_view v, bool& out) noexcept {
    for (std::string_view s : {"on", "1", "true", "yes"}) if (v == s) return out = true;
    for (std::string_view s : {"off", "0", "false", "no"}) if (v == s) { out = false; return true; }
    return false;
}

// Decimal digits only, no sign and no space.
inline bool parse_switch_number(std::string_view v, uint32_t& out) noexcept {
    uint64_t n = 0u;
    for (char c : v) {
        if (c < '0' || c > '9' || (n = n * 10u + uint64_t(c - '0')) > UINT32_MAX) return false;
    }
    if (!v.empty()) out = uint32_t(n);
    return !v.empty();
}

inline bool parse_switch_number(const std::string& v, float& out) noexcept {
    if (v.empty() || std::isspace(static_cast<unsigned char>(v[0]))) return false;
    char* end = nullptr;
    errno = 0;
    const float x = std::strtof(v.c_str(), &end);
    if (errno == ERANGE || end != v.c_str() + v.size() || !std::isfinite(x)) return false;
    out = x;
    return true;
}

inline bool switch_word_known(std::string_view words, std::string_view v) noexcept {
    for (size_t at = 0u; at <= words.size();) {
        const size_t end = std::min(words.find('|', at), words.size());
        if (words.substr(at, end - at) == v) return true;
        at = end + 1u;
    }
    return false;
}

// One value into one row's field; the field is untouched when it is refused.
template <typename L>
bool set_switch_row(L& l, const SwitchRow<L>& r, const std::string& v, std::string* err) {
    const auto no = [&](std::string why) { if (err) *err = std::move(why); return false; };
    const std::string name(r.name);
    if (const auto* b = std::get_if<bool L::*>(&r.field)) {
        bool on = false;
        if (!parse_switch_bool(v, on)) return no("invalid bool for " + name + ": " + v);
        if (on && r.gate && !(l.*r.gate)) return no(name + "=on requires --allow-experimental (default OFF until silicon-verified)");
        l.**b = on;
        if (on && r.also) l.*r.also = true;
        return true;
    }
    if (const auto* s = std::get_if<std::string L::*>(&r.field)) {
        if (!switch_word_known(r.words, v)) return no("invalid " + name + ": " + v);
        l.**s = v;
        return true;
    }
    const auto number = [&](auto field, const char* kind) {
        auto x = l.*field;
        if (!parse_switch_number(v, x)) return no(std::string("invalid ") + kind + " for " + name + ": " + v);
        if ((double(x) < r.lo || double(x) > r.hi) && !(r.zero_ok && x == 0)) return no(r.words);
        l.*field = std::max(x, decltype(x)(r.least));
        return true;
    };
    if (const auto* n = std::get_if<uint32_t L::*>(&r.field)) return number(*n, "integer");
    if (const auto* f = std::get_if<float L::*>(&r.field)) return number(*f, "float");
    return no("not a setting: " + name);
}

// The row a name sets, or null.
template <typename L>
const SwitchRow<L>* find_switch(std::span<const SwitchRow<L>> rows, std::string_view name) noexcept {
    for (const auto& r : rows) if (r.use != SwitchUse::ShowOnly && r.name == name) return &r;
    return nullptr;
}

// Environment switch PREFIX_NAME sets row `name`. Unset, empty and unreadable values keep the field; only a closed
// gate is an error.
template <typename L>
bool env_switch(L& l, std::span<const SwitchRow<L>> rows, std::string_view prefix, const char* env, std::string* err) {
    const char* raw = std::getenv(env);
    if (!raw || !raw[0]) return true;
    const auto lower = [](std::string s) { for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c))); return s; };
    const auto* r = find_switch(rows, lower(std::string(env).substr(prefix.size())));
    if (!r) { if (err) *err = std::string("no row for ") + env; return false; }
    bool on = false;
    if (r->gate && !(l.*r->gate) && parse_switch_bool(lower(raw), on) && on) {
        if (err) *err = std::string(env) + "=1 requires --allow-experimental or BANZ_ALLOW_EXPERIMENTAL=1";
        return false;
    }
    (void)set_switch_row(l, *r, std::holds_alternative<bool L::*>(r->field) ? lower(raw) : std::string(raw), nullptr);
    return true;
}

// {"name":value,..} in row order.
template <typename L>
std::string switches_json(const L& l, std::span<const SwitchRow<L>> rows) {
    std::ostringstream o;
    const auto word = [&o](bool b) { o << (b ? "true" : "false"); };
    char before = '{';
    for (const auto& r : rows) {
        if (r.use == SwitchUse::SetOnly) continue;
        o << before << '"' << r.name << "\":";
        before = ',';
        if (const auto* b = std::get_if<bool L::*>(&r.field)) word(l.**b);
        else if (const auto* n = std::get_if<uint32_t L::*>(&r.field)) o << l.**n;
        else if (const auto* f = std::get_if<float L::*>(&r.field)) o << l.**f;
        else if (const auto* s = std::get_if<std::string L::*>(&r.field)) o << '"' << l.**s << '"';
        else if (const auto* m = std::get_if<bool (L::*)() const noexcept>(&r.field)) word((l.**m)());
        else o << '"' << std::get<std::string (*)(const L&)>(r.field)(l) << '"';
    }
    o << (before == '{' ? "{}" : "}");
    return o.str();
}

}  // namespace banz::core
