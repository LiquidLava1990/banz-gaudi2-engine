// SPDX-License-Identifier: Apache-2.0
#include "banz/core/decoder/shared_checks.hpp"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>

namespace banz::core::decoder {
namespace {

constexpr uint64_t                kNoPlan  = std::numeric_limits<uint64_t>::max() / 4u;
constexpr std::array<uint32_t, 4> kShares  = {16u, 8u, 4u, 2u};
constexpr size_t                  kLayouts = 4096u;  // remembered at most

uint32_t up(uint32_t a, uint32_t b) noexcept { return (a + b - 1u) / b; }

bool follows(const StepRow& a, const StepRow& b) noexcept { return a.slot == b.slot && b.position == a.position + 1; }

bool set_to_1(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, "1") == 0;
}

}  // namespace

uint32_t group_bucket(uint32_t groups) noexcept {
    const uint32_t whole = std::bit_ceil(groups), less = whole / 4u * 3u;
    return less >= groups ? less : whole;
}

bool shared_checks_asked() noexcept { return set_to_1("BANZ_CORE_DECODER_SHARED_CHECKS"); }
bool whole_waves_asked() noexcept { return set_to_1("BANZ_CORE_DECODER_WHOLE_WAVES"); }

std::vector<uint32_t> check_runs(std::span<const StepRow> rows) {
    std::vector<uint32_t> runs;
    for (size_t i = 0u; i < rows.size(); ++i) {
        if (i > 0u && follows(rows[i - 1u], rows[i])) ++runs.back();
        else runs.push_back(1u);
    }
    return runs;
}

CheckRows lay_checks(std::span<const StepRow> rows, const CheckLayout& layout) {
    CheckRows out;
    out.at.resize(rows.size());
    const std::vector<uint32_t> runs = check_runs(rows);
    const auto                  take = [&](bool alone) {
        size_t first = 0u;
        for (const uint32_t n : runs) {
            for (uint32_t i = 0u; (n == 1u) == alone && i < n; ++i) {
                out.at[first + i] = static_cast<uint32_t>(out.rows.size());
                out.rows.push_back(rows[first + i]);
                const bool ends = i + 1u == n;
                while (!alone && ends && (out.rows.size() - layout.singles) % layout.share != 0u) out.rows.push_back(rows[first + i]);
            }
            first += n;
        }
    };
    take(true);
    if (layout.singles > 0u) out.rows.resize(layout.singles, StepRow(out.rows.back()));
    take(false);
    const std::vector<StepRow> last(out.rows.end() - std::ptrdiff_t(layout.share), out.rows.end());
    while (out.rows.size() < layout.rows()) out.rows.insert(out.rows.end(), last.begin(), last.end());
    return out;
}

CheckLayout SharedChecks::with_share(std::span<const uint32_t> runs, uint32_t share) const {
    CheckLayout l;
    l.share = share;
    for (const uint32_t n : runs) {
        if (n == 1u) ++l.singles;
        else l.groups += up(n, share);
    }
    if (l.singles > 0u) l.singles = std::max(l.singles, facts_.singles_run(l.singles));
    l.groups = group_bucket(l.groups);
    return l;
}

uint64_t SharedChecks::waves(uint32_t rows, uint32_t share) {
    if (rows == 0u) return 0u;
    const auto [kept, fresh] = waves_.try_emplace({rows, share}, 0u);
    if (!fresh) return kept->second;
    for (const Kind& k : facts_.kinds) {
        attention::GroupedMmeStep s = k.step;
        s.share = share;
        s.row_keys.assign(rows, k.keys);
        const attention::GroupedMmePlan p = attention::grouped_mme_plan(s, facts_.rates);
        if (!p.valid()) return kept->second = kNoPlan;
        kept->second += uint64_t(p.waves) * k.layers;
    }
    return kept->second;
}

uint64_t SharedChecks::waves(const CheckLayout& l) { return waves(l.singles, 1u) + waves(l.groups * l.share, l.share); }

CheckLayout SharedChecks::layout(std::span<const uint32_t> runs) {
    if (std::all_of(runs.begin(), runs.end(), [](uint32_t n) { return n == 1u; })) return {};
    std::vector<uint32_t> key(runs.begin(), runs.end());
    std::sort(key.begin(), key.end());
    if (layouts_.size() >= kLayouts) layouts_.clear();
    const auto [kept, fresh] = layouts_.try_emplace(std::move(key), CheckLayout{});
    if (!fresh) return kept->second;
    uint32_t all = 0u;
    for (const uint32_t n : runs) all += n;
    uint64_t best = waves(facts_.singles_run(all), 1u);
    for (const uint32_t share : kShares) {
        const CheckLayout l = with_share(runs, share);
        if (l.rows() > facts_.most) continue;
        const uint64_t w = waves(l);
        if (w > best || (w == best && (kept->second.share == 0u || l.rows() >= kept->second.rows()))) continue;
        best = w, kept->second = l;
    }
    return kept->second;
}

}  // namespace banz::core::decoder
