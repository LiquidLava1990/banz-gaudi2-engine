// Load layouts (banz/load/layout.hpp).
#include "banz/load/layout.hpp"

#include <algorithm>
#include <cctype>

namespace banz::load {
namespace {

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "layout: " + why;
    return false;
}

std::string upper(std::string s) {
    for (char& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

} // namespace

bool parse_layout(const std::string& text, Layout& out, std::string* err) {
    const std::string t = upper(text);
    const bool        tp = t.rfind("TP", 0) == 0;
    const bool        ep = t.rfind("EP", 0) == 0;
    const std::string digits = (tp || ep) ? t.substr(2) : std::string();
    const bool        numeric = !digits.empty() && digits.size() <= 2 &&
                         std::all_of(digits.begin(), digits.end(), [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; });
    const uint32_t    n = numeric ? static_cast<uint32_t>(std::stoul(digits)) : 0u;
    if (n < 1u || n > 8u || (ep && n < 2u)) {
        return fail(err, "\"" + text + "\" is not a layout; use TP1 to TP8 or EP2 to EP8");
    }
    out.name    = (tp ? "TP" : "EP") + std::to_string(n);
    out.world   = n;
    out.experts = ep ? ExpertSplit::Whole : ExpertSplit::BySpec;
    return true;
}

ExpertSplit resolve_experts(const Layout& layout, const std::string& spec_ep_mode) {
    if (layout.experts != ExpertSplit::BySpec) return layout.experts;
    return spec_ep_mode == "tp_sharded_experts" ? ExpertSplit::Sliced : ExpertSplit::Whole;
}

bool layout_supported(const Layout& layout, const std::vector<uint32_t>& supported_tp, const std::string& model_id,
                      std::string* err) {
    if (std::find(supported_tp.begin(), supported_tp.end(), layout.world) != supported_tp.end()) return true;
    std::string list;
    for (uint32_t tp : supported_tp) list += (list.empty() ? "" : ", ") + std::to_string(tp);
    return fail(err, model_id + " runs at " + (list.empty() ? "no layout" : "world " + list) + ", not " + layout.name);
}

} // namespace banz::load
