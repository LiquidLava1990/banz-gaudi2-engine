// Prints today's plan and the shape planner's best plan for chat counts 1 to HI on one layout from a cost table.
// Usage: banz_shape_plan TABLE LAYOUT HI FULL OPTIONS TODAY [POSITIONS [GIB_PRICE BOOT_S_PRICE]]
//   LAYOUT     TP1, TP2, TP4, TP8, EP4, EP8 or TP<n>EP<m>
//   FULL       counts up to FULL weigh 1 in the loss; counts above weigh 0.1 (they must still run)
//   OPTIONS    draft options every count may use, e.g. d5,d3,d0
//   TODAY      today's option by chats, e.g. d5:8,d3:24,d0 (d5 up to 8 chats, d3 up to 24, d0 above)
//   POSITIONS  context a chat, 0 for the table's reference context
//   GIB_PRICE, BOOT_S_PRICE  loss points a GiB of plan arena and a second of warm builds cost (default 0)
#include "banz/autotune_shapes.hpp"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

using namespace banz::shapes;

struct TodayRule {
    std::string option;
    uint32_t    max_chats = 0u;
};

std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    size_t start = 0u;
    while (start <= s.size()) {
        const size_t comma = s.find(',', start);
        out.push_back(s.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
        if (comma == std::string::npos) break;
        start = comma + 1u;
    }
    return out;
}

bool read_count(const std::string& s, uint32_t lo, uint32_t hi, uint32_t& out) {
    char* end = nullptr;
    const unsigned long v = std::strtoul(s.c_str(), &end, 10);
    if (s.empty() || end != s.c_str() + s.size() || v < lo || v > hi) return false;
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_today(const std::string& s, std::vector<TodayRule>& out) {
    for (const std::string& item : split_csv(s)) {
        const size_t colon = item.find(':');
        TodayRule r{item.substr(0u, colon), 0xffffffffu};
        if (colon != std::string::npos && !read_count(item.substr(colon + 1u), 1u, 1u << 20, r.max_chats)) {
            return false;
        }
        if (r.option.empty()) return false;
        out.push_back(r);
    }
    return !out.empty();
}

std::string today_for(const std::vector<TodayRule>& rules, uint32_t chats) {
    for (const TodayRule& r : rules) {
        if (chats <= r.max_chats) return r.option;
    }
    return rules.back().option;
}

bool load(const std::string& path, CostTable& t) {
    std::ifstream in(path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::string err;
    if (in.bad() || text.empty() || !parse_cost_table(text, t, &err)) {
        std::fprintf(stderr, "%s: %s\n", path.c_str(), text.empty() ? "empty or unreadable" : err.c_str());
        return false;
    }
    return true;
}

int run(const std::vector<std::string>& a) {
    CostTable t;
    Layout l;
    std::vector<TodayRule> rules;
    uint32_t hi = 0u;
    uint32_t full = 0u;
    uint32_t positions = 0u;
    Limits lim;
    const bool prices = a.size() > 8u;
    if (!load(a[0], t)) return 1;
    if (!parse_layout_name(a[1], l) || !read_count(a[2], 1u, 256u, hi) || !read_count(a[3], 1u, hi, full) ||
        !parse_today(a[5], rules) || (a.size() > 6u && !read_count(a[6], 0u, 1u << 30, positions)) ||
        (prices && (std::sscanf(a[7].c_str(), "%lf", &lim.loss_per_gib) != 1 ||
                    std::sscanf(a[8].c_str(), "%lf", &lim.loss_per_boot_s) != 1))) {
        std::fprintf(stderr, "bad arguments: layout TPn/EPn, 1 <= FULL <= HI <= 256, TODAY like d5:8,d3:24,d0\n");
        return 2;
    }
    std::vector<CountTarget> counts;
    for (uint32_t n = 1u; n <= hi; ++n) {
        counts.push_back(CountTarget{n, n <= full ? 1.0 : 0.1, split_csv(a[4]), today_for(rules, n), positions});
    }
    const PlanResult r = plan_shapes(t, l, counts, lim);
    std::printf("## %s, 1 to %u chats (weight 1 up to %u), context %u\n\ntoday:\n%s", a[1].c_str(), hi, full,
                positions, format_choice(r.live).c_str());
    if (!r.refusal.empty()) {
        std::printf("refused: %s\n", r.refusal.c_str());
        return 1;
    }
    std::printf("best (%u new shapes):\n%s\n", r.best.back().new_shapes, format_choice(r.best.back()).c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 7) {
        std::fprintf(stderr, "usage: %s TABLE LAYOUT HI FULL OPTIONS TODAY [POSITIONS [GIB_PRICE BOOT_S_PRICE]]\n",
                     argv[0]);
        return 2;
    }
    return run(std::vector<std::string>(argv + 1, argv + argc));
}
