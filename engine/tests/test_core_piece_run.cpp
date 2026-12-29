// CTest core_piece_run: the one rule for a piece that could not run as planned (banz/core/piece_run.hpp). A planted
// part says how each try ends; the rule must cover every row once, in order, and never try the same thing twice.
#include "banz/core/piece_run.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using banz::core::PieceEnd;

int g_failed = 0;

void check(bool ok, const std::string& what) {
    std::printf("[%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++g_failed;
}

struct Try {
    uint32_t first, rows;
    bool     windows;
    PieceEnd end;
};

// A part that needs `with` or `without` bytes a row in a region of `region` bytes; windows refuse from row `refuse_at`.
struct Part {
    uint32_t         region = 100u, with = 1u, without = 1u, refuse_at = ~0u;
    std::vector<Try> tries{};

    PieceEnd operator()(uint32_t first, uint32_t rows, bool windows) {
        PieceEnd end = PieceEnd::kRan;
        if (rows * (windows ? with : without) > region) end = PieceEnd::kNoRoom;
        else if (windows && first + rows > refuse_at) end = PieceEnd::kNoWindows;
        tries.push_back({first, rows, windows, end});
        return end;
    }
    // True when the tries that ran cover 0 .. rows once and in order, each inside the region.
    bool covers(uint32_t rows) const {
        uint32_t next = 0u;
        for (const Try& t : tries) {
            if (t.end != PieceEnd::kRan) continue;
            if (t.first != next || t.rows * (t.windows ? with : without) > region) return false;
            next += t.rows;
        }
        return next == rows;
    }
};

void check_plain() {
    Part p;
    check(banz::core::run_piece(100u, false, p) && p.tries.size() == 1u && !p.tries[0].windows, "a piece that fits is one try");
    Part w;
    check(banz::core::run_piece(100u, true, w) && w.tries.size() == 1u && w.tries[0].windows, "with windows on too");
    const auto fails = [](uint32_t, uint32_t, bool) { return PieceEnd::kFailed; };
    check(!banz::core::run_piece(100u, true, fails), "a fault of the card is not tried again");
}

void check_split() {
    Part p{.region = 100u};
    check(banz::core::run_piece(400u, false, p) && p.covers(400u) && p.tries.size() == 7u, "four times the region runs as four quarters");
    Part odd{.region = 100u};
    check(banz::core::run_piece(333u, false, odd) && odd.covers(333u), "an odd piece keeps every row");
    Part never{.region = 0u};
    check(!banz::core::run_piece(8u, false, never) && never.tries.size() == 4u, "a region without room for a row ends, 4 tries");
}

void check_windows_refuse() {
    Part p{.region = 100u, .refuse_at = 0u};
    check(banz::core::run_piece(100u, true, p) && p.tries.size() == 2u && !p.tries[1].windows && p.covers(100u),
          "refused windows: the same rows again without them");
    Part half{.region = 100u, .refuse_at = 100u};
    check(banz::core::run_piece(200u, true, half) && half.covers(200u) && half.tries[1].end == PieceEnd::kRan && half.tries[1].windows,
          "windows run the first half and refuse in the second: only that half runs again");
    Part more{.region = 100u, .with = 1u, .without = 4u, .refuse_at = 0u};
    check(banz::core::run_piece(100u, true, more) && more.covers(100u), "the path without windows needs more than the region: it splits");
    for (const Try& t : more.tries)
        check(!(t.windows && t.first + t.rows <= 100u && t.rows < 100u), "a part of a refused piece does not ask for windows again");
    const auto lies = [](uint32_t, uint32_t, bool) { return PieceEnd::kNoWindows; };
    check(!banz::core::run_piece(8u, false, lies), "no windows asked, windows refused: ends");
}

}  // namespace

int main() {
    check_plain();
    check_split();
    check_windows_refuse();
    std::printf("%s: %d failed\n", g_failed == 0 ? "PASS" : "FAIL", g_failed);
    return g_failed == 0 ? 0 : 1;
}
