// The levers every engine form mirrors (banz/core/shared_levers.hpp): only a set lever reaches the engine, all of them
// reach the registry, and each name of the list is the registry's own name for that field.
#include "banz/core/shared_levers.hpp"

#include <cstdio>
#include <string>
#include <type_traits>

namespace {

// An engine whose own names differ from the registry's for seven levers.
struct Engine : banz::SpeedLevers {
    bool warm_icache = false, cached_ccb = false, prepared_chain = false, lm_head_fp8 = false, sram_scratch = false;
    bool skip_crc = false, slim_swiglu = false, slim_splitkv_short = false;
};

int g_bad = 0;

void check(bool ok, const std::string& what) {
    if (ok) return;
    ++g_bad;
    std::printf("FAIL %s\n", what.c_str());
}

template <typename T>
T other(const T& v) {
    if constexpr (std::is_same_v<T, bool>) return !v;
    else return static_cast<T>(static_cast<int>(v) + 1);
}

}  // namespace

int main() {
    using banz::SpeedLevers;
    size_t      rows = 0u;
    Engine      e{};
    SpeedLevers r{};
    banz::core::each_shared_lever(e, r, [&](std::string_view name, auto& mine, auto& theirs) {
        ++rows;
        const std::string n(name);
        const auto        id = SpeedLevers::find_id(name);
        check(id.has_value(), n + " is a lever");
        if (!id) return;
        const std::string before(r.get_string(*id));
        const auto        kept = theirs;
        theirs                 = other(kept);
        check(std::string(r.get_string(*id)) != before, n + " names its own field");

        mine = kept;
        banz::core::pull_shared_levers(e, r);
        check(mine == kept, n + ": a default stays out of the engine");
        r.sources[static_cast<size_t>(*id)] = banz::LeverSource::Env;
        banz::core::pull_shared_levers(e, r);
        check(mine == theirs, n + ": a set lever reaches the engine");

        SpeedLevers out{};
        banz::core::push_shared_levers(e, out);
        check(std::string(out.get_string(*id)) == std::string(r.get_string(*id)), n + ": reaches the registry");
        r = SpeedLevers{};
        e = Engine{};
    });
    check(rows == 41u, "41 levers");
    std::printf("%s: %zu levers, %d wrong\n", g_bad == 0 ? "PASS" : "FAIL", rows, g_bad);
    return g_bad == 0 ? 0 : 1;
}
