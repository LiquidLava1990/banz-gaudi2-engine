// Per kernel choice of the TPC code load (banz/tpc_code_filter.hpp).
#include "banz/tpc_code_filter.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace ge {
namespace {

constexpr const char* kSkipVar = "BANZ_TPC_CODE_LOAD_SKIP";
constexpr const char* kOnlyVar = "BANZ_TPC_CODE_LOAD_ONLY";

bool name_char_ok(char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '.';
}

// `text` split at commas into sorted unique names; false with `err` naming `var` at an empty or bad name.
bool split_names(const char* var, std::string_view text, std::vector<std::string>& out, std::string* err) {
    out.clear();
    for (size_t start = 0; start <= text.size();) {
        const size_t end = std::min(text.find(',', start), text.size());
        const std::string_view name = text.substr(start, end - start);
        if (name.empty() || !std::all_of(name.begin(), name.end(), name_char_ok)) {
            if (err != nullptr) {
                *err = std::string(var) + ": bad kernel name \"" + std::string(name) +
                       "\" (comma separated kernel names of A-Z a-z 0-9 _ .)";
            }
            return false;
        }
        out.emplace_back(name);
        start = end + 1;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return true;
}

bool listed(const std::vector<std::string>& sorted, std::string_view name) noexcept {
    return std::binary_search(sorted.begin(), sorted.end(), name,
                              [](std::string_view a, std::string_view b) noexcept { return a < b; });
}

std::string joined(const std::vector<std::string>& names) {
    std::string out;
    for (const auto& n : names) out += (out.empty() ? "" : ",") + n;
    return out;
}

const char* kind_word(TpcCodeFilterKind kind) noexcept {
    switch (kind) {
    case TpcCodeFilterKind::kAll:  return "all";
    case TpcCodeFilterKind::kSkip: return "skip";
    case TpcCodeFilterKind::kOnly: return "only";
    case TpcCodeFilterKind::kNone: return "refused";
    }
    return "refused";
}

// False with `err` when an only list names a kernel of the never-load table: that kernel would not load, so the arm
// would not be the one its list asks for.
bool only_list_loadable(const TpcCodeKernelFilter& f, std::string* err) {
    if (f.kind != TpcCodeFilterKind::kOnly) return true;
    for (const auto& n : f.names) {
        if (tpc_code_never_load(n) == nullptr) continue;
        if (err != nullptr) *err = std::string(kOnlyVar) + " names " + n + tpc_code_never_load_note(n) + ": drop it";
        return false;
    }
    return true;
}

}  // namespace

const TpcCodeNeverLoad* tpc_code_never_load(std::string_view name) noexcept {
    for (const TpcCodeNeverLoad& k : kTpcCodeNeverLoad) {
        if (k.name == name) return &k;
    }
    return nullptr;
}

std::string tpc_code_never_load_note(std::string_view name) {
    const TpcCodeNeverLoad* k = tpc_code_never_load(name);
    if (k == nullptr) return {};
    return " (never bulk loaded: " + std::string(k->reason) + "; web " + std::string(k->web_row) + ")";
}

bool parse_tpc_code_kernel_filter(const char* skip, const char* only, TpcCodeKernelFilter& out, std::string* err) {
    const bool has_skip = skip != nullptr && skip[0] != '\0';
    const bool has_only = only != nullptr && only[0] != '\0';
    out = TpcCodeKernelFilter{};
    if (!has_skip && !has_only) return true;
    if (has_skip && has_only) {
        if (err != nullptr) *err = std::string(kSkipVar) + " and " + kOnlyVar + " are both set: set one of them";
        out.kind = TpcCodeFilterKind::kNone;
        return false;
    }
    TpcCodeKernelFilter f;
    f.kind = has_skip ? TpcCodeFilterKind::kSkip : TpcCodeFilterKind::kOnly;
    if (!split_names(has_skip ? kSkipVar : kOnlyVar, has_skip ? skip : only, f.names, err) ||
        !only_list_loadable(f, err)) {
        out.kind = TpcCodeFilterKind::kNone;
        return false;
    }
    out = std::move(f);
    return true;
}

const TpcCodeKernelFilter& tpc_code_kernel_filter_from_env() {
    static const TpcCodeKernelFilter filter = [] {
        TpcCodeKernelFilter f;
        std::string why;
        if (!parse_tpc_code_kernel_filter(std::getenv(kSkipVar), std::getenv(kOnlyVar), f, &why)) {
            std::fprintf(stderr, "[TPC-CODE-FILTER] %s; no kernel loads\n", why.c_str());
        }
        return f;
    }();
    return filter;
}

bool tpc_code_kernel_loads(const TpcCodeKernelFilter& f, std::string_view name) noexcept {
    if (tpc_code_never_load(name) != nullptr) return false;
    switch (f.kind) {
    case TpcCodeFilterKind::kAll:  return true;
    case TpcCodeFilterKind::kSkip: return !listed(f.names, name);
    case TpcCodeFilterKind::kOnly: return listed(f.names, name);
    case TpcCodeFilterKind::kNone: return false;
    }
    return false;
}

std::string tpc_code_filter_summary(const TpcCodeKernelFilter& f, const std::vector<std::string>& kernels) {
    std::vector<std::string> loads, left_out, missing;
    for (const auto& k : kernels) (tpc_code_kernel_loads(f, k) ? loads : left_out).push_back(k);
    if (f.kind == TpcCodeFilterKind::kAll && left_out.empty()) return {};
    for (const auto& n : f.names) {
        if (std::find(kernels.begin(), kernels.end(), n) == kernels.end()) missing.push_back(n);
    }
    // No variable but a kernel of the never-load table left out reads as a skip of it.
    const TpcCodeFilterKind shown = f.kind == TpcCodeFilterKind::kAll ? TpcCodeFilterKind::kSkip : f.kind;
    std::string s = std::string("kernel filter ") + kind_word(shown) + ": loads=" + std::to_string(loads.size());
    if (shown == TpcCodeFilterKind::kOnly) s += " (" + joined(loads) + ")";
    s += " left_out=" + std::to_string(left_out.size());
    if (shown == TpcCodeFilterKind::kSkip) s += " (" + joined(left_out) + ")";
    s += " missing=" + std::to_string(missing.size());
    if (!missing.empty()) s += " (" + joined(missing) + ")";
    return s;
}

std::string tpc_code_kernel_name(std::string_view elf_path) {
    const size_t slash = elf_path.find_last_of('/');
    std::string_view name = slash == std::string_view::npos ? elf_path : elf_path.substr(slash + 1);
    if (name.size() > 2u && name.substr(name.size() - 2u) == ".o") name.remove_suffix(2u);
    return std::string(name);
}

bool tpc_code_regions_note_kernel(const void* owner, TpcCodeLoad mode, std::string_view name, uint64_t text_va,
                                  uint64_t text_bytes, const TpcCodeKernelFilter& f) {
    if (!tpc_code_kernel_loads(f, name)) {
        tpc_code_regions_note_left_out(owner, mode, text_va, text_bytes);
        return false;
    }
    return tpc_code_regions_note(owner, mode, text_va, text_bytes);
}

std::string tpc_code_filter_line(TpcCodeLoad mode, const TpcCodeKernelFilter& f, const std::vector<std::string>& kernels,
                                 std::string_view loader) {
    if (mode == TpcCodeLoad::kOff) return {};
    const std::string summary = tpc_code_filter_summary(f, kernels);
    return summary.empty() ? summary : "[TPC-CODE-FILTER] " + std::string(loader) + ": " + summary;
}

}  // namespace ge
