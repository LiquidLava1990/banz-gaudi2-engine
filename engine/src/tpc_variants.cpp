// BANZ_TPC_VARIANTS: a kernel's .text from another build of the same kernel (banz/tpc_variants.hpp).
#include "banz/tpc_variants.hpp"

#include "banz/core/ab_switch.hpp"
#include "banz/kernel_binders.hpp"
#include "banz/tpc_code_filter.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <utility>

namespace ge {
namespace {

using banz::binders::KernelArg;
using banz::binders::KernelArgLayout;
using banz::binders::LayoutRegistry;

const banz::core::ab::Fixed g_variant_turns{
    kTpcVariantsEnv, "a kernel is loaded once at the start, under one name; two builds of it would both have to be loaded "
                     "and every launch pick one"};

std::vector<std::string_view> split(std::string_view text, char sep) {
    std::vector<std::string_view> out;
    size_t start = 0u;
    for (size_t at = text.find(sep); at != std::string_view::npos; at = text.find(sep, start)) {
        out.push_back(text.substr(start, at - start));
        start = at + 1u;
    }
    out.push_back(text.substr(start));
    return out;
}

bool same_args(const KernelArgLayout& a, const KernelArgLayout& b) {
    return std::equal(a.args.begin(), a.args.end(), b.args.begin(), b.args.end(),
                      [](const KernelArg& x, const KernelArg& y) { return x.name == y.name && x.type == y.type; });
}

// Why one "<kernel>:<variant>" entry is refused ("" when it is taken, with `out` filled).
std::string entry_refusal(std::string_view entry, const LayoutRegistry& layouts, const std::set<std::string>& seen,
                          TpcVariant& out) {
    const size_t colon = entry.find(':');
    if (colon == std::string_view::npos || colon == 0u || colon + 1u == entry.size() ||
        entry.find(':', colon + 1u) != std::string_view::npos) {
        return "'" + std::string(entry) + "' is not <kernel>:<variant>";
    }
    out = TpcVariant{std::string(entry.substr(0u, colon)), std::string(entry.substr(colon + 1u))};
    if (out.kernel == out.variant) return out.kernel + " is mapped to itself";
    if (seen.count(out.kernel) != 0u) return out.kernel + " is named twice";
    const KernelArgLayout* kernel  = layouts.find(out.kernel);
    const KernelArgLayout* variant = layouts.find(out.variant);
    if (kernel == nullptr || variant == nullptr) {
        return (kernel == nullptr ? out.kernel : out.variant) +
               " has no argument layout (engine/src/kernel_arg_layouts.inc)";
    }
    if (!same_args(*kernel, *variant)) return out.variant + " takes other arguments than " + out.kernel;
    return {};
}

void report(const TpcVariantTable& t) {
    if (!t.error.empty()) {
        std::fprintf(stderr, "[ERROR] %s: every TPC kernel load is refused\n", t.error.c_str());
        return;
    }
    for (const TpcVariant& r : t.rows) {
        std::fprintf(stderr, "[INFO] %s: loads of %s.o read %s.o\n", kTpcVariantsEnv, r.kernel.c_str(),
                     r.variant.c_str());
    }
}

}  // namespace

TpcVariantTable parse_tpc_variants(std::string_view text, const LayoutRegistry& layouts) {
    TpcVariantTable       t;
    std::set<std::string> seen;
    if (text.empty()) return t;
    for (const std::string_view entry : split(text, ',')) {
        TpcVariant        row;
        const std::string why = entry_refusal(entry, layouts, seen, row);
        if (!why.empty()) {
            return TpcVariantTable{{}, std::string(kTpcVariantsEnv) + ": " + why + "; fix the entry or unset it"};
        }
        seen.insert(row.kernel);
        t.rows.push_back(std::move(row));
    }
    return t;
}

const TpcVariantTable& tpc_variants() {
    static const TpcVariantTable table = [] {
        const char*     v = std::getenv(kTpcVariantsEnv);
        TpcVariantTable t = parse_tpc_variants(v == nullptr ? "" : v, LayoutRegistry::builtin());
        report(t);
        return t;
    }();
    return table;
}

std::string tpc_variant_path(const std::string& obj_path, const TpcVariantTable& table) {
    const std::string stem = tpc_code_kernel_name(obj_path);
    const auto row = std::find_if(table.rows.begin(), table.rows.end(),
                                  [&stem](const TpcVariant& r) { return r.kernel == stem; });
    if (row == table.rows.end()) return obj_path;
    const size_t slash = obj_path.find_last_of('/');
    return (slash == std::string::npos ? std::string() : obj_path.substr(0u, slash + 1u)) + row->variant + ".o";
}

std::string tpc_variant_read_note(const std::string& obj_path, const std::string& read_path, uint32_t raw_size) {
    if (read_path == obj_path) return {};
    const size_t slash = obj_path.find_last_of('/');
    const std::string file = slash == std::string::npos ? obj_path : obj_path.substr(slash + 1u);
    return std::string(kTpcVariantsEnv) + ": read " + read_path + " for " + file + " (" + std::to_string(raw_size) +
           " B of .text)";
}

std::string switch_variant_note(std::string_view env, bool switch_on, std::string_view kernel,
                                std::string_view variant, const TpcVariantTable& table) {
    const bool loaded = std::any_of(table.rows.begin(), table.rows.end(), [&](const TpcVariant& r) {
        return r.kernel == kernel && r.variant == variant;
    });
    const std::string names = std::string(variant) + " for " + std::string(kernel);
    if (switch_on && !loaded) {
        return std::string(env) + "=1 has no effect: " + kTpcVariantsEnv + " does not load " + names;
    }
    if (!switch_on && loaded) {
        return std::string(kTpcVariantsEnv) + " loads " + names + " but " + std::string(env) +
               " is not 1: the variant runs as the kernel it replaces";
    }
    return {};
}

}  // namespace ge
